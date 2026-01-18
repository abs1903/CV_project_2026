# Copyright (c) 2021, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

from socket import has_dualstack_ipv6
import sys
import copy
import traceback
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.fft
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.cm
import dnnlib
from torch_utils.ops import upfirdn2d
import legacy # pylint: disable=import-error

#----------------------------------------------------------------------------

class CapturedException(Exception):
    def __init__(self, msg=None):
        if msg is None:
            _type, value, _traceback = sys.exc_info()
            assert value is not None
            if isinstance(value, CapturedException):
                msg = str(value)
            else:
                msg = traceback.format_exc()
        assert isinstance(msg, str)
        super().__init__(msg)

#----------------------------------------------------------------------------

class CaptureSuccess(Exception):
    def __init__(self, out):
        super().__init__()
        self.out = out

#----------------------------------------------------------------------------

def add_watermark_np(input_image_array, watermark_text="AI Generated"):
    image = Image.fromarray(np.uint8(input_image_array)).convert("RGBA")

    # Initialize text image
    txt = Image.new('RGBA', image.size, (255, 255, 255, 0))
    font = ImageFont.truetype('arial.ttf', round(25/512*image.size[0]))
    d = ImageDraw.Draw(txt)

    text_width, text_height = font.getsize(watermark_text)
    text_position = (image.size[0] - text_width - 10, image.size[1] - text_height - 10)
    text_color = (255, 255, 255, 128)  # white color with the alpha channel set to semi-transparent

    # Draw the text onto the text canvas
    d.text(text_position, watermark_text, font=font, fill=text_color)

    # Combine the image with the watermark
    watermarked = Image.alpha_composite(image, txt)
    watermarked_array = np.array(watermarked)
    return watermarked_array

#----------------------------------------------------------------------------

class PyramidFusion:
    """Pyramid Fusion module for multi-scale feature fusion in drag editing."""
    
    def __init__(self, scales=[1.0, 0.5, 0.25], weights=None, device='cuda'):
        """
        Initialize Pyramid Fusion.
        
        Args:
            scales: List of scale factors for pyramid levels (default: [1.0, 0.5, 0.25])
            weights: List of weights for each scale level (if None, use equal weights)
            device: Device to run computations on
        """
        self.scales = scales
        self.device = device
        if weights is None:
            # Use inverse scale as weight (larger scale = more weight)
            self.weights = [1.0 / (s ** 0.5) for s in scales]
            # Normalize weights to sum to 1
            total_weight = sum(self.weights)
            self.weights = [w / total_weight for w in self.weights]
        else:
            self.weights = weights
        assert len(self.scales) == len(self.weights), "scales and weights must have same length"
    
    def build_pyramid(self, feature, scales=None):
        """
        Build feature pyramid from a single feature map.
        
        Args:
            feature: Input feature tensor [B, C, H, W]
            scales: List of scales (if None, use self.scales)
            
        Returns:
            List of feature tensors at different scales
        """
        if scales is None:
            scales = self.scales
        pyramid = []
        _, _, H, W = feature.shape
        for scale in scales:
            if abs(scale - 1.0) < 1e-6:
                # Original scale
                pyramid.append(feature)
            else:
                # Downscale or upscale
                new_H, new_W = int(H * scale), int(W * scale)
                if new_H < 1:
                    new_H = 1
                if new_W < 1:
                    new_W = 1
                pyramid.append(F.interpolate(feature, size=(new_H, new_W), mode='bilinear', align_corners=False))
        return pyramid
    
    def fuse_pyramid_losses(self, losses_by_scale):
        """
        Fuse losses from multiple pyramid levels.
        
        Args:
            losses_by_scale: List of losses, one per scale level
            
        Returns:
            Fused loss scalar
        """
        assert len(losses_by_scale) == len(self.weights), "losses and weights must have same length"
        fused_loss = 0.0
        for loss, weight in zip(losses_by_scale, self.weights):
            fused_loss += weight * loss
        return fused_loss
    
    def scale_points(self, points, scale_factor):
        """
        Scale point coordinates by a factor.
        
        Args:
            points: List of points [[y, x], ...]
            scale_factor: Scale factor to apply
            
        Returns:
            List of scaled points
        """
        return [[p[0] * scale_factor, p[1] * scale_factor] for p in points]
    
    def scale_targets(self, targets, scale_factor):
        """Scale target coordinates by a factor."""
        return [[t[0] * scale_factor, t[1] * scale_factor] for t in targets]
    
    def scale_mask(self, mask, scale_factor):
        """
        Scale mask tensor by a factor.
        
        Args:
            mask: Mask tensor [H, W] or [B, 1, H, W]
            scale_factor: Scale factor to apply
            
        Returns:
            Scaled mask tensor
        """
        if mask is None:
            return None
        if mask.dim() == 2:
            mask = mask.unsqueeze(0).unsqueeze(0)
        _, _, H, W = mask.shape
        new_H, new_W = int(H * scale_factor), int(W * scale_factor)
        if new_H < 1:
            new_H = 1
        if new_W < 1:
            new_W = 1
        scaled_mask = F.interpolate(mask.float(), size=(new_H, new_W), mode='bilinear', align_corners=False)
        if mask.dim() == 2:
            scaled_mask = scaled_mask.squeeze(0).squeeze(0)
        return scaled_mask

#----------------------------------------------------------------------------

class Renderer:
    def __init__(self, disable_timing=False):
        self._device        = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
        self._dtype         = torch.float32 if self._device.type == 'mps' else torch.float64
        self._pkl_data      = dict()    # {pkl: dict | CapturedException, ...}
        self._networks      = dict()    # {cache_key: torch.nn.Module, ...}
        self._pinned_bufs   = dict()    # {(shape, dtype): torch.Tensor, ...}
        self._cmaps         = dict()    # {name: torch.Tensor, ...}
        self._is_timing     = False
        if not disable_timing:
            self._start_event   = torch.cuda.Event(enable_timing=True)
            self._end_event     = torch.cuda.Event(enable_timing=True)
        self._disable_timing = disable_timing
        self._net_layers    = dict()    # {cache_key: [dnnlib.EasyDict, ...], ...}
        self._pyramid_fusion = None  # Will be initialized when needed

    def render(self, **args):
        if self._disable_timing:
            self._is_timing = False
        else:
            self._start_event.record(torch.cuda.current_stream(self._device))
            self._is_timing = True
        res = dnnlib.EasyDict()
        try:
            init_net = False
            if not hasattr(self, 'G'):
                init_net = True
            if hasattr(self, 'pkl'):
                if self.pkl != args['pkl']:
                    init_net = True
            if hasattr(self, 'w_load'):
                if self.w_load is not args['w_load']:
                    init_net = True
            if hasattr(self, 'w0_seed'):
                if self.w0_seed != args['w0_seed']:
                    init_net = True
            if hasattr(self, 'w_plus'):
                if self.w_plus != args['w_plus']:
                    init_net = True
            if args['reset_w']:
                init_net = True
            res.init_net = init_net
            if init_net:
                self.init_network(res, **args)
            self._render_drag_impl(res, **args)
        except:
            res.error = CapturedException()
        if not self._disable_timing:
            self._end_event.record(torch.cuda.current_stream(self._device))
        if 'image' in res:
            # Check if res.image is already a PIL Image
            was_pil = isinstance(res.image, Image.Image)
            if was_pil:
                # Convert PIL Image to numpy array for watermark
                res.image = np.array(res.image)
                res.image = add_watermark_np(res.image, 'AI Generated')
                # Convert back to PIL Image if it was originally PIL
                res.image = Image.fromarray(res.image)
            else:
                # res.image is a torch.Tensor
                res.image = self.to_cpu(res.image).detach().numpy()
                res.image = add_watermark_np(res.image, 'AI Generated')
                # Convert to PIL Image if to_pil was requested
                if args.get('to_pil', False):
                    res.image = Image.fromarray(res.image)
        if 'stats' in res:
            res.stats = self.to_cpu(res.stats).detach().numpy()
        if 'error' in res:
            res.error = str(res.error)
        # if 'stop' in res and res.stop:

        if self._is_timing and not self._disable_timing:
            self._end_event.synchronize()
            res.render_time = self._start_event.elapsed_time(self._end_event) * 1e-3
            self._is_timing = False
        return res

    def get_network(self, pkl, key, **tweak_kwargs):
        data = self._pkl_data.get(pkl, None)
        if data is None:
            print(f'Loading "{pkl}"... ', end='', flush=True)
            try:
                with dnnlib.util.open_url(pkl, verbose=False) as f:
                    data = legacy.load_network_pkl(f)
                print('Done.')
            except:
                data = CapturedException()
                print('Failed!')
            self._pkl_data[pkl] = data
            self._ignore_timing()
        if isinstance(data, CapturedException):
            raise data

        orig_net = data[key]
        cache_key = (orig_net, self._device, tuple(sorted(tweak_kwargs.items())))
        net = self._networks.get(cache_key, None)
        if net is None:
            try:
                if 'stylegan2' in pkl:
                    from training.networks_stylegan2 import Generator
                elif 'stylegan3' in pkl:
                    from training.networks_stylegan3 import Generator
                elif 'stylegan_human' in pkl:
                    from stylegan_human.training_scripts.sg2.training.networks import Generator
                else:
                    raise NameError('Cannot infer model type from pkl name!')

                print(data[key].init_args)
                print(data[key].init_kwargs)
                if 'stylegan_human' in pkl:
                    net = Generator(*data[key].init_args, **data[key].init_kwargs, square=False, padding=True)
                else:
                    net = Generator(*data[key].init_args, **data[key].init_kwargs)
                net.load_state_dict(data[key].state_dict())
                net.to(self._device)
            except:
                net = CapturedException()
            self._networks[cache_key] = net
            self._ignore_timing()
        if isinstance(net, CapturedException):
            raise net
        return net

    def _get_pinned_buf(self, ref):
        key = (tuple(ref.shape), ref.dtype)
        buf = self._pinned_bufs.get(key, None)
        if buf is None:
            buf = torch.empty(ref.shape, dtype=ref.dtype).pin_memory()
            self._pinned_bufs[key] = buf
        return buf

    def to_device(self, buf):
        return self._get_pinned_buf(buf).copy_(buf).to(self._device)

    def to_cpu(self, buf):
        return self._get_pinned_buf(buf).copy_(buf).clone()

    def _ignore_timing(self):
        self._is_timing = False

    def _apply_cmap(self, x, name='viridis'):
        cmap = self._cmaps.get(name, None)
        if cmap is None:
            cmap = matplotlib.cm.get_cmap(name)
            cmap = cmap(np.linspace(0, 1, num=1024), bytes=True)[:, :3]
            cmap = self.to_device(torch.from_numpy(cmap))
            self._cmaps[name] = cmap
        hi = cmap.shape[0] - 1
        x = (x * hi + 0.5).clamp(0, hi).to(torch.int64)
        x = torch.nn.functional.embedding(x, cmap)
        return x

    def init_network(self, res,
        pkl             = None,
        w0_seed         = 0,
        w_load          = None,
        w_plus          = True,
        noise_mode      = 'const',
        trunc_psi       = 0.7,
        trunc_cutoff    = None,
        input_transform = None,
        lr              = 0.001,
        **kwargs
        ):
        # Dig up network details.
        self.pkl = pkl
        G = self.get_network(pkl, 'G_ema')
        self.G = G
        res.img_resolution = G.img_resolution
        res.num_ws = G.num_ws
        res.has_noise = any('noise_const' in name for name, _buf in G.synthesis.named_buffers())
        res.has_input_transform = (hasattr(G.synthesis, 'input') and hasattr(G.synthesis.input, 'transform'))

        # Set input transform.
        if res.has_input_transform:
            m = np.eye(3)
            try:
                if input_transform is not None:
                    m = np.linalg.inv(np.asarray(input_transform))
            except np.linalg.LinAlgError:
                res.error = CapturedException()
            G.synthesis.input.transform.copy_(torch.from_numpy(m))

        # Generate random latents.
        self.w0_seed = w0_seed
        self.w_load = w_load

        if self.w_load is None:
            # Generate random latents.
            z = torch.from_numpy(np.random.RandomState(w0_seed).randn(1, 512)).to(self._device, dtype=self._dtype)

            # Run mapping network.
            label = torch.zeros([1, G.c_dim], device=self._device)
            w = G.mapping(z, label, truncation_psi=trunc_psi, truncation_cutoff=trunc_cutoff)
        else:
            w = self.w_load.clone().to(self._device)

        self.w0 = w.detach().clone()
        self.w_plus = w_plus
        if w_plus:
            self.w = w.detach()
        else:
            self.w = w[:, 0, :].detach()
        self.w.requires_grad = True
        self.w_optim = torch.optim.Adam([self.w], lr=lr)

        self.feat_refs = None
        self.points0_pt = None

    def update_lr(self, lr):

        del self.w_optim
        self.w_optim = torch.optim.Adam([self.w], lr=lr)
        print(f'Rebuild optimizer with lr: {lr}')
        print('    Remain feat_refs and points0_pt')

    def _render_drag_impl(self, res,
        points          = [],
        targets         = [],
        mask            = None,
        lambda_mask     = 10,
        reg             = 0,
        feature_idx     = 5,
        r1              = 3,
        r2              = 12,
        random_seed     = 0,
        noise_mode      = 'const',
        trunc_psi       = 0.7,
        force_fp32      = False,
        layer_name      = None,
        sel_channels    = 3,
        base_channel    = 0,
        img_scale_db    = 0,
        img_normalize   = False,
        untransform     = False,
        is_drag         = False,
        reset           = False,
        to_pil          = False,
        use_pyramid_fusion = False,
        pyramid_scales  = [1.0, 0.5, 0.25],
        momentum_step_size = 1.0,
        **kwargs
    ):
        G = self.G
        ws = self.w
        if ws.dim() == 2:
            ws = ws.unsqueeze(1).repeat(1,6,1)
        ws = torch.cat([ws[:,:6,:], self.w0[:,6:,:]], dim=1)
        if hasattr(self, 'points'):
            if len(points) != len(self.points):
                reset = True
        if reset:
            self.feat_refs = None
            self.points0_pt = None
            self.prev_tracked_points = None  # Initialize previous tracked points for momentum
            self.prev_tracked_points_feat = {}  # Initialize for pyramid fusion
        self.points = points

        # Run synthesis network.
        label = torch.zeros([1, G.c_dim], device=self._device)
        img, feat = G(ws, label, truncation_psi=trunc_psi, noise_mode=noise_mode, input_is_w=True, return_feature=True)

        h, w = G.img_resolution, G.img_resolution

        if is_drag:
            # Initialize Pyramid Fusion if enabled
            if use_pyramid_fusion:
                if self._pyramid_fusion is None or self._pyramid_fusion.scales != pyramid_scales:
                    self._pyramid_fusion = PyramidFusion(scales=pyramid_scales, device=self._device)
            
            # Original single-scale path (when pyramid fusion is disabled)
            if not use_pyramid_fusion:
                X = torch.linspace(0, h, h)
                Y = torch.linspace(0, w, w)
                xx, yy = torch.meshgrid(X, Y)
                feat_resize = F.interpolate(feat[feature_idx], [h, w], mode='bilinear')
                if self.feat_refs is None:
                    self.feat0_resize = F.interpolate(feat[feature_idx].detach(), [h, w], mode='bilinear')
                    self.feat_refs = []
                    for point in points:
                        py, px = round(point[0]), round(point[1])
                        self.feat_refs.append(self.feat0_resize[:,:,py,px])
                    self.points0_pt = torch.Tensor(points).unsqueeze(0).to(self._device) # 1, N, 2

                # Point tracking with feature matching and momentum
                with torch.no_grad():
                    # Initialize previous tracked points if needed
                    if self.prev_tracked_points is None:
                        self.prev_tracked_points = [list(p) for p in points]
                    
                    for j, point in enumerate(points):
                        r = round(r2 / 512 * h)
                        up = max(point[0] - r, 0)
                        down = min(point[0] + r + 1, h)
                        left = max(point[1] - r, 0)
                        right = min(point[1] + r + 1, w)
                        feat_patch = feat_resize[:,:,up:down,left:right]
                        L2 = torch.linalg.norm(feat_patch - self.feat_refs[j].reshape(1,-1,1,1), dim=1)
                        _, idx = torch.min(L2.view(1,-1), -1)
                        width = right - left
                        tracked_point = [idx.item() // width + up, idx.item() % width + left]
                        
                        # Apply momentum step size when movement is large
                        prev_point = self.prev_tracked_points[j]
                        movement = ((tracked_point[0] - prev_point[0])**2 + (tracked_point[1] - prev_point[1])**2)**0.5
                        
                        # If movement is large, use momentum step size to smooth the update
                        if momentum_step_size < 1.0 and movement > 5.0:  # Threshold for large movement
                            # Interpolate between previous point and tracked point
                            new_point = [
                                prev_point[0] + (tracked_point[0] - prev_point[0]) * momentum_step_size,
                                prev_point[1] + (tracked_point[1] - prev_point[1]) * momentum_step_size
                            ]
                            points[j] = new_point
                            self.prev_tracked_points[j] = new_point
                        else:
                            # Normal update
                            points[j] = tracked_point
                            self.prev_tracked_points[j] = tracked_point

                res.points = [[point[0], point[1]] for point in points]

                # Motion supervision
                loss_motion = 0
                res.stop = True
                for j, point in enumerate(points):
                    direction = torch.Tensor([targets[j][1] - point[1], targets[j][0] - point[0]])
                    if torch.linalg.norm(direction) > max(2 / 512 * h, 2):
                        res.stop = False
                    if torch.linalg.norm(direction) > 1:
                        distance = ((xx.to(self._device) - point[0])**2 + (yy.to(self._device) - point[1])**2)**0.5
                        relis, reljs = torch.where(distance < round(r1 / 512 * h))
                        direction = direction / (torch.linalg.norm(direction) + 1e-7)
                        gridh = (relis+direction[1]) / (h-1) * 2 - 1
                        gridw = (reljs+direction[0]) / (w-1) * 2 - 1
                        grid = torch.stack([gridw,gridh], dim=-1).unsqueeze(0).unsqueeze(0)
                        target = F.grid_sample(feat_resize.float(), grid, align_corners=True).squeeze(2)
                        loss_motion += F.l1_loss(feat_resize[:,:,relis,reljs].detach(), target)

                # Store loss_motion for loss curve plotting
                res.loss_motion = loss_motion.item() if isinstance(loss_motion, torch.Tensor) else float(loss_motion)
                
                loss = loss_motion
                if mask is not None:
                    if mask.min() == 0 and mask.max() == 1:
                        mask_usq = mask.to(self._device).unsqueeze(0).unsqueeze(0)
                        loss_fix = F.l1_loss(feat_resize * mask_usq, self.feat0_resize * mask_usq)
                        loss += lambda_mask * loss_fix

                loss += reg * F.l1_loss(ws, self.w0)  # latent code regularization
                if not res.stop:
                    self.w_optim.zero_grad()
                    loss.backward()
                    self.w_optim.step()
            
            else:
                # Pyramid Fusion path: multi-scale drag editing
                # Build feature pyramid
                feat_pyramid = self._pyramid_fusion.build_pyramid(feat[feature_idx])
                
                # Initialize feature references for each scale if needed
                if self.feat_refs is None:
                    self.feat_refs = {}  # Changed to dict to store refs per scale
                    self.feat0_pyramid = {}
                    self.points0_pt = torch.Tensor(points).unsqueeze(0).to(self._device) # 1, N, 2
                
                # Process each scale in the pyramid
                losses_by_scale = []
                tracked_points_list = []
                res.stop = True
                
                for scale_idx, scale in enumerate(pyramid_scales):
                    # Get feature at current scale
                    feat_scale = feat_pyramid[scale_idx]
                    # Get actual feature dimensions (not image dimensions)
                    _, _, feat_h, feat_w = feat_scale.shape
                    
                    # Convert image coordinates to feature coordinates
                    # Points are in image coordinate system [y, x] where y, x are in [0, h] and [0, w]
                    feat_points = []
                    feat_targets = []
                    for point in points:
                        feat_y = point[0] * feat_h / h
                        feat_x = point[1] * feat_w / w
                        feat_points.append([feat_y, feat_x])
                    for target in targets:
                        feat_ty = target[0] * feat_h / h
                        feat_tx = target[1] * feat_w / w
                        feat_targets.append([feat_ty, feat_tx])
                    
                    # Initialize references for this scale
                    if scale not in self.feat_refs:
                        self.feat0_pyramid[scale] = feat_scale.detach()
                        self.feat_refs[scale] = []
                        for point_feat in feat_points:
                            # Clamp to valid feature dimensions
                            feat_y = max(0, min(int(round(point_feat[0])), feat_h - 1))
                            feat_x = max(0, min(int(round(point_feat[1])), feat_w - 1))
                            self.feat_refs[scale].append(self.feat0_pyramid[scale][:,:,feat_y,feat_x])
                    
                    # Create coordinate grids for this scale using feature dimensions
                    X = torch.linspace(0, feat_h, feat_h)
                    Y = torch.linspace(0, feat_w, feat_w)
                    xx, yy = torch.meshgrid(X, Y, indexing='ij')
                    xx = xx.to(self._device)
                    yy = yy.to(self._device)
                    
                    # Point tracking at current scale (in feature coordinates) with momentum
                    tracked_points_feat = feat_points.copy()
                    # Initialize previous tracked points for this scale if needed
                    if not hasattr(self, 'prev_tracked_points_feat') or scale not in self.prev_tracked_points_feat:
                        if not hasattr(self, 'prev_tracked_points_feat'):
                            self.prev_tracked_points_feat = {}
                        self.prev_tracked_points_feat[scale] = [list(p) for p in feat_points]
                    
                    with torch.no_grad():
                        for j, point_feat in enumerate(tracked_points_feat):
                            r = round(r2 / 512 * feat_h)  # Scale r2 to feature space
                            up = max(int(round(point_feat[0])) - r, 0)
                            down = min(int(round(point_feat[0])) + r + 1, feat_h)
                            left = max(int(round(point_feat[1])) - r, 0)
                            right = min(int(round(point_feat[1])) + r + 1, feat_w)
                            if down > up and right > left:
                                feat_patch = feat_scale[:,:,up:down,left:right]
                                L2 = torch.linalg.norm(feat_patch - self.feat_refs[scale][j].reshape(1,-1,1,1), dim=1)
                                _, idx = torch.min(L2.view(1,-1), -1)
                                width = right - left
                                if width > 0:
                                    tracked_point_feat = [idx.item() // width + up, idx.item() % width + left]
                                    
                                    # Apply momentum step size when movement is large
                                    prev_point_feat = self.prev_tracked_points_feat[scale][j]
                                    movement = ((tracked_point_feat[0] - prev_point_feat[0])**2 + 
                                               (tracked_point_feat[1] - prev_point_feat[1])**2)**0.5
                                    
                                    # If movement is large, use momentum step size to smooth the update
                                    if momentum_step_size < 1.0 and movement > 5.0:  # Threshold for large movement
                                        # Interpolate between previous point and tracked point
                                        new_point_feat = [
                                            prev_point_feat[0] + (tracked_point_feat[0] - prev_point_feat[0]) * momentum_step_size,
                                            prev_point_feat[1] + (tracked_point_feat[1] - prev_point_feat[1]) * momentum_step_size
                                        ]
                                        tracked_points_feat[j] = new_point_feat
                                        self.prev_tracked_points_feat[scale][j] = new_point_feat
                                    else:
                                        # Normal update
                                        tracked_points_feat[j] = tracked_point_feat
                                        self.prev_tracked_points_feat[scale][j] = tracked_point_feat
                    
                    # Convert tracked points back to image coordinates for final result
                    tracked_points_img = []
                    for point_feat in tracked_points_feat:
                        img_y = point_feat[0] * h / feat_h
                        img_x = point_feat[1] * w / feat_w
                        tracked_points_img.append([img_y, img_x])
                    tracked_points_list.append(tracked_points_img)
                    
                    # Motion supervision at current scale (in feature coordinates)
                    loss_motion_scale = 0
                    for j, point_feat in enumerate(tracked_points_feat):
                        target_feat = feat_targets[j]
                        direction = torch.Tensor([target_feat[1] - point_feat[1], target_feat[0] - point_feat[0]]).to(self._device)
                        if torch.linalg.norm(direction) > max(2 / 512 * feat_h, 2):
                            res.stop = False
                        if torch.linalg.norm(direction) > 1:
                            distance = ((xx.to(self._device) - point_feat[0])**2 + (yy.to(self._device) - point_feat[1])**2)**0.5
                            relis, reljs = torch.where(distance < round(r1 / 512 * feat_h))
                            if len(relis) > 0:
                                direction = direction / (torch.linalg.norm(direction) + 1e-7)
                                gridh = (relis + direction[1]) / (feat_h - 1) * 2 - 1
                                gridw = (reljs + direction[0]) / (feat_w - 1) * 2 - 1
                                grid = torch.stack([gridw, gridh], dim=-1).unsqueeze(0).unsqueeze(0)
                                target = F.grid_sample(feat_scale.float(), grid, align_corners=True).squeeze(2)
                                loss_motion_scale += F.l1_loss(feat_scale[:,:,relis,reljs].detach(), target)
                    
                    losses_by_scale.append(loss_motion_scale)
                
                # Fuse losses from all scales
                loss_motion = self._pyramid_fusion.fuse_pyramid_losses(losses_by_scale)
                
                # Store loss_motion for loss curve plotting
                res.loss_motion = loss_motion.item() if isinstance(loss_motion, torch.Tensor) else float(loss_motion)
                
                # Use the finest scale (scale=1.0) for point tracking result
                if tracked_points_list:
                    points = tracked_points_list[0]  # Use finest scale tracking
                res.points = [[point[0], point[1]] for point in points]
                
                # Mask loss (apply at finest scale only)
                loss = loss_motion
                if mask is not None:
                    if mask.min() == 0 and mask.max() == 1:
                        feat_finest = feat_pyramid[0]  # Finest scale
                        feat0_finest = self.feat0_pyramid[pyramid_scales[0]]
                        mask_usq = mask.to(self._device).unsqueeze(0).unsqueeze(0)
                        mask_resized = F.interpolate(mask_usq, size=(h, w), mode='bilinear', align_corners=False)
                        loss_fix = F.l1_loss(feat_finest * mask_resized, feat0_finest * mask_resized)
                        loss += lambda_mask * loss_fix

                loss += reg * F.l1_loss(ws, self.w0)  # latent code regularization
                if not res.stop:
                    self.w_optim.zero_grad()
                    loss.backward()
                    self.w_optim.step()

        # Scale and convert to uint8.
        img = img[0]
        if img_normalize:
            img = img / img.norm(float('inf'), dim=[1,2], keepdim=True).clip(1e-8, 1e8)
        img = img * (10 ** (img_scale_db / 20))
        img = (img * 127.5 + 128).clamp(0, 255).to(torch.uint8).permute(1, 2, 0)
        if to_pil:
            from PIL import Image
            img = img.cpu().numpy()
            img = Image.fromarray(img)
        res.image = img
        res.w = ws.detach().cpu().numpy()

#----------------------------------------------------------------------------
