import os
import os.path as osp
from argparse import ArgumentParser
from functools import partial

import gradio as gr
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt

import dnnlib
from gradio_utils import (ImageMask, draw_mask_on_image, draw_points_on_image,
                          get_latest_points_pair, get_valid_mask,
                          on_change_single_global_state)
from viz.renderer import Renderer, add_watermark_np

parser = ArgumentParser()
parser.add_argument('--share', action='store_true', default=False,
                    help='Create a public share link (requires internet connection)')
parser.add_argument('--cache-dir', type=str, default='./checkpoints')
parser.add_argument(
    "--listen",
    action="store_true",
    help="launch gradio with 0.0.0.0 as server name, allowing to respond to network requests",
)
args = parser.parse_args()

cache_dir = args.cache_dir

device = 'cuda'


def reverse_point_pairs(points):
    new_points = []
    for p in points:
        new_points.append([p[1], p[0]])
    return new_points


def perform_gan_inversion(renderer, target_image, pkl_path, w_plus=True, 
                          num_steps=100, lr=0.01, trunc_psi=0.7, trunc_cutoff=None):
    """
    Perform GAN inversion to encode a target image into StyleGAN latent space.
    
    Args:
        renderer: Renderer instance
        target_image: PIL Image or numpy array of target image
        pkl_path: Path to StyleGAN checkpoint
        w_plus: Whether to use w+ space (True) or w space (False)
        num_steps: Number of optimization steps
        lr: Learning rate for optimization
        trunc_psi: Truncation psi
        trunc_cutoff: Truncation cutoff
        
    Returns:
        Optimized latent code w as numpy array
    """
    # Convert image to tensor
    if isinstance(target_image, Image.Image):
        # Convert to RGB if needed
        if target_image.mode != 'RGB':
            target_image = target_image.convert('RGB')
        target_image = np.array(target_image)
    if isinstance(target_image, np.ndarray):
        # Convert to RGB if needed
        if len(target_image.shape) == 2:
            # Grayscale image, convert to RGB
            target_image = np.stack([target_image] * 3, axis=2)
        elif len(target_image.shape) == 3:
            if target_image.shape[2] == 4:
                # RGBA image, convert to RGB
                target_image = target_image[:, :, :3]
            elif target_image.shape[2] == 1:
                # Single channel, convert to RGB
                target_image = np.repeat(target_image, 3, axis=2)
        # Resize to match generator resolution
        G = renderer.get_network(pkl_path, 'G_ema')
        target_res = G.img_resolution
        target_pil = Image.fromarray(target_image).resize((target_res, target_res), Image.LANCZOS)
        target_image = np.array(target_pil)
    
    # Normalize to [-1, 1]
    target_tensor = torch.from_numpy(target_image).float().to(renderer._device)
    target_tensor = target_tensor.permute(2, 0, 1).unsqueeze(0)  # [1, 3, H, W]
    target_tensor = (target_tensor / 127.5 - 1.0).clamp(-1, 1)
    
    # Initialize latent code
    G = renderer.get_network(pkl_path, 'G_ema')
    z = torch.randn(1, 512, device=renderer._device, dtype=renderer._dtype)
    label = torch.zeros([1, G.c_dim], device=renderer._device)
    
    # Get initial w
    with torch.no_grad():
        w0 = G.mapping(z, label, truncation_psi=trunc_psi, truncation_cutoff=trunc_cutoff)
    
    if w_plus:
        w = w0.detach().clone()
    else:
        w = w0[:, 0, :].detach().clone()
    
    w.requires_grad = True
    optimizer = torch.optim.Adam([w], lr=lr)
    
    # Optimization loop
    print(f'Performing GAN inversion with {num_steps} steps...')
    for step in range(num_steps):
        optimizer.zero_grad()
        
        # Generate image from current latent
        if w_plus:
            ws = w
        else:
            ws = w.unsqueeze(1).repeat(1, G.num_ws, 1)
        
        gen_image, _ = G(ws, label, truncation_psi=trunc_psi, noise_mode='const', 
                         input_is_w=True, return_feature=False)
        
        # Resize generated image to match target
        gen_image = gen_image[0]
        gen_image = (gen_image * 127.5 + 128).clamp(0, 255).to(torch.uint8)
        gen_image = F.interpolate(gen_image.unsqueeze(0).float(), 
                                  size=(target_res, target_res), 
                                  mode='bilinear', align_corners=False).squeeze(0)
        gen_image = (gen_image / 127.5 - 1.0).clamp(-1, 1)
        
        # Compute loss
        loss = F.mse_loss(gen_image, target_tensor)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        if (step + 1) % 20 == 0:
            print(f'  Step {step+1}/{num_steps}, Loss: {loss.item():.6f}')
    
    print('GAN inversion completed!')
    # Return as numpy array
    w_result = w.detach().cpu()
    if isinstance(w_result, torch.Tensor):
        w_result = w_result.numpy()
    return w_result


def clear_state(global_state, target=None):
    """Clear target history state from global_state
    If target is not defined, points and mask will be both removed.
    1. set global_state['points'] as empty dict
    2. set global_state['mask'] as full-one mask.
    3. clear loss_history when clearing points or all states
    """
    if target is None:
        target = ['point', 'mask']
    if not isinstance(target, list):
        target = [target]
    if 'point' in target:
        global_state['points'] = dict()
        # Clear loss_history when clearing points
        global_state['loss_history'] = []
        print('Clear Points State!')
    if 'mask' in target:
        image_raw = global_state["images"]["image_raw"]
        global_state['mask'] = np.ones((image_raw.size[1], image_raw.size[0]),
                                       dtype=np.uint8)
        print('Clear mask State!')

    return global_state


def init_images(global_state, w_load=None):
    """This function is called only ones with Gradio App is started.
    0. pre-process global_state, unpack value from global_state of need
    1. Re-init renderer
    2. run `renderer._render_drag_impl` with `is_drag=False` to generate
       new image
    3. Assign images to global state and re-generate mask
    
    Args:
        global_state: Global state dictionary or gr.State
        w_load: Optional latent code to load (for user uploaded images)
    """

    if isinstance(global_state, gr.State):
        state = global_state.value
    else:
        state = global_state

    # Debug: print whether using w_load or seed
    if w_load is not None:
        print(f'[init_images] Using w_load (uploaded image), shape: {w_load.shape}')
    else:
        print(f'[init_images] Using seed: {state["params"]["seed"]} (random generation)')

    state['renderer'].init_network(
        state['generator_params'],  # res
        valid_checkpoints_dict[state['pretrained_weight']],  # pkl
        state['params']['seed'],  # w0_seed, (only used if w_load is None)
        w_load,  # w_load - can be None (random) or loaded latent code
        state['params']['latent_space'] == 'w+',  # w_plus
        'const',
        state['params']['trunc_psi'],  # trunc_psi,
        state['params']['trunc_cutoff'],  # trunc_cutoff,
        None,  # input_transform
        state['params']['lr']  # lr,
    )
    
    # Verify that renderer is using the correct latent
    if w_load is not None:
        renderer_w_load = state['renderer'].w_load
        if renderer_w_load is not None:
            print(f'[init_images] Renderer w_load confirmed, shape: {renderer_w_load.shape}')
        else:
            print(f'[init_images] WARNING: Renderer w_load is None!')

    state['renderer']._render_drag_impl(state['generator_params'],
                                        is_drag=False,
                                        to_pil=True)

    init_image = state['generator_params'].image
    state['images']['image_orig'] = init_image
    state['images']['image_raw'] = init_image
    state['images']['image_show'] = Image.fromarray(
        add_watermark_np(np.array(init_image)))
    state['mask'] = np.ones((init_image.size[1], init_image.size[0]),
                            dtype=np.uint8)
    
    # Update global_state if it's a gr.State wrapper
    if isinstance(global_state, gr.State):
        global_state.value = state
    
    return global_state


def update_image_draw(image, points, mask, show_mask, global_state=None):

    image_draw = draw_points_on_image(image, points)
    if show_mask and mask is not None and not (mask == 0).all() and not (
            mask == 1).all():
        image_draw = draw_mask_on_image(image_draw, mask)

    image_draw = Image.fromarray(add_watermark_np(np.array(image_draw)))
    if global_state is not None:
        global_state['images']['image_show'] = image_draw
    return image_draw


def preprocess_mask_info(global_state, image):
    """Function to handle mask information.
    1. last_mask is None: Do not need to change mask, return mask
    2. last_mask is not None:
        2.1 global_state is remove_mask:
        2.2 global_state is add_mask:
    """
    if isinstance(image, dict):
        last_mask = get_valid_mask(image['mask'])
    else:
        last_mask = None
    mask = global_state['mask']

    # mask in global state is a placeholder with all 1.
    if (mask == 1).all():
        mask = last_mask

    # last_mask = global_state['last_mask']
    editing_mode = global_state['editing_state']

    if last_mask is None:
        return global_state

    if editing_mode == 'remove_mask':
        updated_mask = np.clip(mask - last_mask, 0, 1)
        print(f'Last editing_state is {editing_mode}, do remove.')
    elif editing_mode == 'add_mask':
        updated_mask = np.clip(mask + last_mask, 0, 1)
        print(f'Last editing_state is {editing_mode}, do add.')
    else:
        updated_mask = mask
        print(f'Last editing_state is {editing_mode}, '
              'do nothing to mask.')

    global_state['mask'] = updated_mask
    # global_state['last_mask'] = None  # clear buffer
    return global_state


valid_checkpoints_dict = {
    f.split('/')[-1].split('.')[0]: osp.join(cache_dir, f)
    for f in os.listdir(cache_dir)
    if (f.endswith('pkl') and osp.exists(osp.join(cache_dir, f)))
}
print(f'File under cache_dir ({cache_dir}):')
print(os.listdir(cache_dir))
print('Valid checkpoint file:')
print(valid_checkpoints_dict)

init_pkl = 'stylegan2_lions_512_pytorch'

with gr.Blocks() as app:

    # renderer = Renderer()
    global_state = gr.State({
        "images": {
            # image_orig: the original image, change with seed/model is changed
            # image_raw: image with mask and points, change durning optimization
            # image_show: image showed on screen
        },
        "temporal_params": {
            # stop
        },
        'mask':
        None,  # mask for visualization, 1 for editing and 0 for unchange
        'last_mask': None,  # last edited mask
        'show_mask': True,  # add button
        "generator_params": dnnlib.EasyDict(),
        "params": {
            "seed": 0,
            "motion_lambda": 20,
            "r1_in_pixels": 3,
            "r2_in_pixels": 12,
            "magnitude_direction_in_pixels": 1.0,
            "latent_space": "w+",
            "trunc_psi": 0.7,
            "trunc_cutoff": None,
            "lr": 0.001,
            "use_pyramid_fusion": False,
            "pyramid_scales": [1.0, 0.5, 0.25],
            "momentum_step_size": 1.0,  # Momentum step size for smooth point tracking
        },
        "device": device,
        "draw_interval": 1,
        "renderer": Renderer(disable_timing=True),
        "points": {},
        "curr_point": None,
        "curr_type_point": "start",
        'editing_state': 'add_points',
        'pretrained_weight': init_pkl,
        'loss_history': [],  # Initialize loss_history as empty list
    })

    # init image
    global_state = init_images(global_state)

    with gr.Row():

        with gr.Row():

            # Left --> tools
            with gr.Column(scale=3):

                # Pickle
                with gr.Row():

                    with gr.Column(scale=1, min_width=10):
                        gr.Markdown(value='Pickle', show_label=False)

                    with gr.Column(scale=4, min_width=10):
                        form_pretrained_dropdown = gr.Dropdown(
                            choices=list(valid_checkpoints_dict.keys()),
                            label="Pretrained Model",
                            value=init_pkl,
                        )

                # Latent
                with gr.Row():
                    with gr.Column(scale=1, min_width=10):
                        gr.Markdown(value='Latent', show_label=False)

                    with gr.Column(scale=4, min_width=10):
                        form_seed_number = gr.Number(
                            value=global_state.value['params']['seed'],
                            interactive=True,
                            label="Seed",
                        )
                        form_lr_number = gr.Number(
                            value=global_state.value["params"]["lr"],
                            interactive=True,
                            label="Step Size")

                        with gr.Row():
                            with gr.Column(scale=2, min_width=10):
                                form_reset_image = gr.Button("Reset Image")
                            with gr.Column(scale=3, min_width=10):
                                form_latent_space = gr.Radio(
                                    ['w', 'w+'],
                                    value=global_state.value['params']
                                    ['latent_space'],
                                    interactive=True,
                                    label='Latent space to optimize',
                                    show_label=False,
                                )
                        
                        # Image Upload Section
                        form_upload_image = gr.Image(
                            label="Upload Image (Optional)",
                            type="pil",
                            interactive=True,
                        )
                        form_upload_btn = gr.Button("Load Uploaded Image", variant="secondary")
                        form_inversion_steps = gr.Number(
                            value=100,
                            interactive=True,
                            label="Inversion Steps",
                            precision=0,
                        )
                        form_inversion_lr = gr.Number(
                            value=0.01,
                            interactive=True,
                            label="Inversion LR",
                        )

                # Drag
                with gr.Row():
                    with gr.Column(scale=1, min_width=10):
                        gr.Markdown(value='Drag', show_label=False)
                    with gr.Column(scale=4, min_width=10):
                        with gr.Row():
                            with gr.Column(scale=1, min_width=10):
                                enable_add_points = gr.Button('Add Points')
                            with gr.Column(scale=1, min_width=10):
                                undo_points = gr.Button('Reset Points')
                        with gr.Row():
                            with gr.Column(scale=1, min_width=10):
                                form_start_btn = gr.Button("Start")
                            with gr.Column(scale=1, min_width=10):
                                form_stop_btn = gr.Button("Stop")

                        form_steps_number = gr.Number(value=0,
                                                      label="Steps",
                                                      interactive=False)

                # Mask
                with gr.Row():
                    with gr.Column(scale=1, min_width=10):
                        gr.Markdown(value='Mask', show_label=False)
                    with gr.Column(scale=4, min_width=10):
                        enable_add_mask = gr.Button('Edit Flexible Area')
                        with gr.Row():
                            with gr.Column(scale=1, min_width=10):
                                form_reset_mask_btn = gr.Button("Reset mask")
                            with gr.Column(scale=1, min_width=10):
                                show_mask = gr.Checkbox(
                                    label='Show Mask',
                                    value=global_state.value['show_mask'],
                                    show_label=False)

                        with gr.Row():
                            form_lambda_number = gr.Number(
                                value=global_state.value["params"]
                                ["motion_lambda"],
                                interactive=True,
                                label="Lambda",
                            )
                            form_momentum_step_size = gr.Number(
                                value=global_state.value["params"]["momentum_step_size"],
                                interactive=True,
                                label="Momentum Step Size",
                                minimum=0.0,
                                maximum=1.0,
                                step=0.1,
                            )

                # Pyramid Fusion
                with gr.Row():
                    with gr.Column(scale=1, min_width=10):
                        gr.Markdown(value='Pyramid', show_label=False)
                    with gr.Column(scale=4, min_width=10):
                        form_use_pyramid_fusion = gr.Checkbox(
                            label='Enable Pyramid Fusion',
                            value=global_state.value["params"]["use_pyramid_fusion"],
                            interactive=True,
                        )
                
                # Loss Curve
                with gr.Row():
                    with gr.Column(scale=1, min_width=10):
                        gr.Markdown(value='Loss', show_label=False)
                    with gr.Column(scale=4, min_width=10):
                        form_save_loss_curve_btn = gr.Button("Download Loss Curve", variant="secondary")
                        form_loss_curve_file = gr.File(
                            label="Loss Curve",
                            visible=True,
                            interactive=False
                        )

                form_draw_interval_number = gr.Number(
                    value=global_state.value["draw_interval"],
                    label="Draw Interval (steps)",
                    interactive=True,
                    visible=False)

            # Right --> Image
            with gr.Column(scale=8):
                form_image = ImageMask(
                    value=global_state.value['images']['image_show'],
                    brush_radius=20).style(
                        width=768,
                        height=768)  # NOTE: hard image size code here.
    gr.Markdown("""
        ## Quick Start

        1. Select desired `Pretrained Model` and adjust `Seed` to generate an
           initial image, OR upload your own image using `Upload Image` and click `Load Uploaded Image`.
        2. Click on image to add control points.
        3. Click `Start` and enjoy it!

        ## Advance Usage

        1. **Upload Custom Image**: You can upload your own image and perform GAN inversion:
           - Upload an image using the `Upload Image` component
           - Adjust `Inversion Steps` (default: 100) and `Inversion LR` (default: 0.01) if needed
           - Click `Load Uploaded Image` to encode the image into StyleGAN latent space
           - Note: The inversion process may take some time depending on the number of steps
        2. Change `Step Size` to adjust learning rate in drag optimization.
        3. Select `w` or `w+` to change latent space to optimize:
        * Optimize on `w` space may cause greater influence to the image.
        * Optimize on `w+` space may work slower than `w`, but usually achieve
          better results.
        * Note that changing the latent space will reset the image, points and
          mask (this has the same effect as `Reset Image` button).
        4. Click `Edit Flexible Area` to create a mask and constrain the
           unmasked region to remain unchanged.
        """)
    gr.HTML("""
        <style>
            .container {
                position: absolute;
                height: 50px;
                text-align: center;
                line-height: 50px;
                width: 100%;
            }
        </style>
        <div class="container">
        Gradio demo supported by
        <img src="https://avatars.githubusercontent.com/u/10245193?s=200&v=4" height="20" width="20" style="display:inline;">
        <a href="https://github.com/open-mmlab/mmagic">OpenMMLab MMagic</a>
        </div>
        """)

    # Network & latents tab listeners
    def on_change_pretrained_dropdown(pretrained_value, global_state):
        """Function to handle model change.
        1. Set pretrained value to global_state
        2. Re-init images and clear all states
        """

        global_state['pretrained_weight'] = pretrained_value
        init_images(global_state)
        clear_state(global_state)

        return global_state, global_state["images"]['image_show']

    form_pretrained_dropdown.change(
        on_change_pretrained_dropdown,
        inputs=[form_pretrained_dropdown, global_state],
        outputs=[global_state, form_image],
    )

    def on_click_reset_image(global_state):
        """Reset image to the original one and clear all states
        1. Re-init images
        2. Clear all states
        """

        init_images(global_state)
        clear_state(global_state)

        return global_state, global_state['images']['image_show']

    form_reset_image.click(
        on_click_reset_image,
        inputs=[global_state],
        outputs=[global_state, form_image],
    )

    def on_click_upload_image(global_state, uploaded_image, inversion_steps, inversion_lr):
        """Function to handle uploaded image.
        1. Perform GAN inversion to encode the image
        2. Initialize renderer with the inverted latent code
        3. Clear all states
        """
        if uploaded_image is None:
            print('No image uploaded!')
            if isinstance(global_state, gr.State):
                state = global_state.value
            else:
                state = global_state
            return global_state, state['images']['image_show']
        
        try:
            # Handle gr.State wrapper
            if isinstance(global_state, gr.State):
                state = global_state.value
            else:
                state = global_state
            
            print(f'=' * 50)
            print(f'Starting GAN inversion for uploaded image...')
            print(f'Inversion steps: {inversion_steps}, LR: {inversion_lr}')
            print(f'Model: {state["pretrained_weight"]}')
            print(f'Latent space: {"w+" if state["params"]["latent_space"] == "w+" else "w"}')
            print(f'=' * 50)
            
            pkl_path = valid_checkpoints_dict[state['pretrained_weight']]
            w_plus = state['params']['latent_space'] == 'w+'
            
            # Perform GAN inversion
            w_load_np = perform_gan_inversion(
                state['renderer'],
                uploaded_image,
                pkl_path,
                w_plus=w_plus,
                num_steps=int(inversion_steps),
                lr=float(inversion_lr),
                trunc_psi=state['params']['trunc_psi'],
                trunc_cutoff=state['params']['trunc_cutoff']
            )
            
            print(f'GAN inversion completed. w_load_np shape: {w_load_np.shape}, dtype: {w_load_np.dtype}')
            
            # Convert numpy array to torch tensor and ensure correct shape
            w_load = torch.from_numpy(w_load_np).float()
            print(f'After torch.from_numpy, w_load shape: {w_load.shape}, dtype: {w_load.dtype}')
            
            # Ensure w_load is on the correct device
            w_load = w_load.to(state['renderer']._device)
            print(f'After .to(device), w_load shape: {w_load.shape}, device: {w_load.device}')
            
            # Ensure correct shape for renderer.init_network
            # NOTE: renderer.init_network expects w_load to be [1, num_ws, 512] shape
            # regardless of w_plus setting, because it will extract w or w+ internally
            G = state['renderer'].get_network(pkl_path, 'G_ema')
            num_ws = G.num_ws
            print(f'Generator num_ws: {num_ws}, w_plus: {w_plus}')
            
            # Always convert to [1, num_ws, 512] shape for renderer
            if w_load.dim() == 2:
                # If shape is [1, 512], expand to [1, num_ws, 512]
                w_load = w_load.unsqueeze(1).repeat(1, num_ws, 1)
                print(f'Expanded w_load from [1, 512] to [1, {num_ws}, 512]')
            elif w_load.dim() == 3:
                if w_load.shape[1] != num_ws:
                    # Adjust to match num_ws
                    if w_load.shape[1] < num_ws:
                        # Repeat to fill
                        repeat_times = (num_ws // w_load.shape[1]) + 1
                        w_load = w_load.repeat(1, repeat_times, 1)[:, :num_ws, :]
                    else:
                        # Truncate
                        w_load = w_load[:, :num_ws, :]
                    print(f'Adjusted w_load shape to [1, {num_ws}, 512]')
            
            print(f'Final w_load shape for renderer: {w_load.shape}')
            
            print(f'Before init_images, w_load is not None: {w_load is not None}')
            print('Initializing renderer with inverted latent code...')
            # Initialize images with the inverted latent code
            init_images(global_state, w_load=w_load)
            clear_state(global_state)
            
            # Update state if it's a gr.State wrapper
            if isinstance(global_state, gr.State):
                state = global_state.value
            
            print('=' * 50)
            print('Image uploaded and inverted successfully!')
            print('=' * 50)
            return global_state, state['images']['image_show']
            
        except Exception as e:
            print('=' * 50)
            print(f'ERROR processing uploaded image: {e}')
            print('=' * 50)
            import traceback
            traceback.print_exc()
            if isinstance(global_state, gr.State):
                state = global_state.value
            else:
                state = global_state
            return global_state, state['images']['image_show']

    form_upload_btn.click(
        on_click_upload_image,
        inputs=[global_state, form_upload_image, form_inversion_steps, form_inversion_lr],
        outputs=[global_state, form_image],
    )

    # Update parameters
    def on_change_update_image_seed(seed, global_state):
        """Function to handle generation seed change.
        1. Set seed to global_state
        2. Re-init images and clear all states
        """

        global_state["params"]["seed"] = int(seed)
        init_images(global_state)
        clear_state(global_state)

        return global_state, global_state['images']['image_show']

    form_seed_number.change(
        on_change_update_image_seed,
        inputs=[form_seed_number, global_state],
        outputs=[global_state, form_image],
    )

    def on_click_latent_space(latent_space, global_state):
        """Function to reset latent space to optimize.
        NOTE: this function we reset the image and all controls
        1. Set latent-space to global_state
        2. Re-init images and clear all state
        """

        global_state['params']['latent_space'] = latent_space
        init_images(global_state)
        clear_state(global_state)

        return global_state, global_state['images']['image_show']

    form_latent_space.change(on_click_latent_space,
                             inputs=[form_latent_space, global_state],
                             outputs=[global_state, form_image])

    # ==== Params
    form_lambda_number.change(
        partial(on_change_single_global_state, ["params", "motion_lambda"]),
        inputs=[form_lambda_number, global_state],
        outputs=[global_state],
    )
    
    form_momentum_step_size.change(
        partial(on_change_single_global_state, ["params", "momentum_step_size"]),
        inputs=[form_momentum_step_size, global_state],
        outputs=[global_state],
    )

    # Pyramid Fusion parameter update
    form_use_pyramid_fusion.change(
        partial(on_change_single_global_state, ["params", "use_pyramid_fusion"]),
        inputs=[form_use_pyramid_fusion, global_state],
        outputs=[global_state],
    )

    def on_change_lr(lr, global_state):
        if lr == 0:
            print('lr is 0, do nothing.')
            return global_state
        else:
            global_state["params"]["lr"] = lr
            renderer = global_state['renderer']
            renderer.update_lr(lr)
            print('New optimizer: ')
            print(renderer.w_optim)
        return global_state

    form_lr_number.change(
        on_change_lr,
        inputs=[form_lr_number, global_state],
        outputs=[global_state],
    )

    def on_click_start(global_state, image):
        p_in_pixels = []
        t_in_pixels = []
        valid_points = []

        # handle of start drag in mask editing mode
        global_state = preprocess_mask_info(global_state, image)

        # Prepare the points for the inference
        if len(global_state["points"]) == 0:
            # yield on_click_start_wo_points(global_state, image)
            image_raw = global_state['images']['image_raw']
            update_image_draw(
                image_raw,
                global_state['points'],
                global_state['mask'],
                global_state['show_mask'],
                global_state,
            )

            yield (
                global_state,
                0,
                global_state['images']['image_show'],
                # gr.File.update(visible=False),
                gr.Button.update(interactive=True),
                gr.Button.update(interactive=True),
                gr.Button.update(interactive=True),
                gr.Button.update(interactive=True),
                gr.Button.update(interactive=True),
                # latent space
                gr.Radio.update(interactive=True),
                gr.Button.update(interactive=True),
                # NOTE: disable stop button
                gr.Button.update(interactive=False),

                # update other comps
                gr.Dropdown.update(interactive=True),
                gr.Number.update(interactive=True),
                gr.Number.update(interactive=True),
                gr.Button.update(interactive=True),
                gr.Button.update(interactive=True),
                gr.Checkbox.update(interactive=True),
                # gr.Number.update(interactive=True),
                gr.Number.update(interactive=True),
            )
        else:

            # Transform the points into torch tensors
            for key_point, point in global_state["points"].items():
                try:
                    p_start = point.get("start_temp", point["start"])
                    p_end = point["target"]

                    if p_start is None or p_end is None:
                        continue

                except KeyError:
                    continue

                p_in_pixels.append(p_start)
                t_in_pixels.append(p_end)
                valid_points.append(key_point)

            mask = torch.tensor(global_state['mask']).float()
            drag_mask = 1 - mask

            renderer: Renderer = global_state["renderer"]
            global_state['temporal_params']['stop'] = False
            global_state['editing_state'] = 'running'

            # reverse points order
            p_to_opt = reverse_point_pairs(p_in_pixels)
            t_to_opt = reverse_point_pairs(t_in_pixels)
            print('Running with:')
            print(f'    Source: {p_in_pixels}')
            print(f'    Target: {t_in_pixels}')
            step_idx = 0
            loss_history = []  # Store loss_motion values for each step
            global_state['loss_history'] = loss_history  # Store in global_state for access
            while True:
                if global_state["temporal_params"]["stop"]:
                    break

                # do drage here!
                renderer._render_drag_impl(
                    global_state['generator_params'],
                    p_to_opt,  # point
                    t_to_opt,  # target
                    drag_mask,  # mask,
                    global_state['params']['motion_lambda'],  # lambda_mask
                    reg=0,
                    feature_idx=5,  # NOTE: do not support change for now
                    r1=global_state['params']['r1_in_pixels'],  # r1
                    r2=global_state['params']['r2_in_pixels'],  # r2
                    # random_seed     = 0,
                    # noise_mode      = 'const',
                    trunc_psi=global_state['params']['trunc_psi'],
                    # force_fp32      = False,
                    # layer_name      = None,
                    # sel_channels    = 3,
                    # base_channel    = 0,
                    # img_scale_db    = 0,
                    # img_normalize   = False,
                    # untransform     = False,
                    is_drag=True,
                    use_pyramid_fusion=global_state['params']['use_pyramid_fusion'],
                    pyramid_scales=global_state['params']['pyramid_scales'],
                    momentum_step_size=global_state['params']['momentum_step_size'],
                    to_pil=True)
                
                # Record loss_motion for loss curve
                generator_params = global_state['generator_params']
                loss_motion = None
                if hasattr(generator_params, 'loss_motion'):
                    loss_motion = generator_params.loss_motion
                elif isinstance(generator_params, dict) and 'loss_motion' in generator_params:
                    loss_motion = generator_params['loss_motion']
                
                if loss_motion is not None:
                    loss_history.append(loss_motion)
                    global_state['loss_history'] = loss_history  # Update global_state
                    print(f'Step {step_idx}: loss_motion = {loss_motion:.6f}')

                if step_idx % global_state['draw_interval'] == 0:
                    print('Current Source:')
                    for key_point, p_i, t_i in zip(valid_points, p_to_opt,
                                                   t_to_opt):
                        global_state["points"][key_point]["start_temp"] = [
                            p_i[1],
                            p_i[0],
                        ]
                        global_state["points"][key_point]["target"] = [
                            t_i[1],
                            t_i[0],
                        ]
                        start_temp = global_state["points"][key_point][
                            "start_temp"]
                        print(f'    {start_temp}')

                    image_result = global_state['generator_params']['image']
                    image_draw = update_image_draw(
                        image_result,
                        global_state['points'],
                        global_state['mask'],
                        global_state['show_mask'],
                        global_state,
                    )
                    global_state['images']['image_raw'] = image_result

                yield (
                    global_state,
                    step_idx,
                    global_state['images']['image_show'],
                    # gr.File.update(visible=False),
                    gr.Button.update(interactive=False),
                    gr.Button.update(interactive=False),
                    gr.Button.update(interactive=False),
                    gr.Button.update(interactive=False),
                    gr.Button.update(interactive=False),
                    # latent space
                    gr.Radio.update(interactive=False),
                    gr.Button.update(interactive=False),
                    # enable stop button in loop
                    gr.Button.update(interactive=True),

                    # update other comps
                    gr.Dropdown.update(interactive=False),
                    gr.Number.update(interactive=False),
                    gr.Number.update(interactive=False),
                    gr.Button.update(interactive=False),
                    gr.Button.update(interactive=False),
                    gr.Checkbox.update(interactive=False),
                    # gr.Number.update(interactive=False),
                    gr.Number.update(interactive=False),
                )

                # increate step
                step_idx += 1

            image_result = global_state['generator_params']['image']
            global_state['images']['image_raw'] = image_result
            image_draw = update_image_draw(image_result,
                                           global_state['points'],
                                           global_state['mask'],
                                           global_state['show_mask'],
                                           global_state)

            # Plot and save Loss Curve
            # Use loss_history from global_state to ensure we have the latest data
            final_loss_history = global_state.get('loss_history', loss_history)
            loss_curve_path = osp.join(osp.dirname(osp.abspath(__file__)), 'loss_curve.png')
            if len(final_loss_history) > 0:
                plt.figure(figsize=(10, 6))
                plt.plot(range(len(final_loss_history)), final_loss_history, 'b-', linewidth=2, marker='o', markersize=4)
                plt.xlabel('Step', fontsize=12)
                plt.ylabel('Loss Motion', fontsize=12)
                plt.title('Loss Motion Curve During Drag Editing', fontsize=14, fontweight='bold')
                plt.grid(True, alpha=0.3)
                plt.tight_layout()
                
                # Save loss curve plot
                plt.savefig(loss_curve_path, dpi=150, bbox_inches='tight')
                plt.close()
                print(f'Loss curve saved to: {loss_curve_path}')
                print(f'Total steps: {len(final_loss_history)}, Final loss_motion: {final_loss_history[-1]:.6f}')
            else:
                # Save empty/info message if no loss data
                print('Warning: No loss data recorded. Loss curve not generated.')
                # Remove old loss curve file if exists
                if osp.exists(loss_curve_path):
                    try:
                        os.remove(loss_curve_path)
                    except:
                        pass

            # fp = NamedTemporaryFile(suffix=".png", delete=False)
            # image_result.save(fp, "PNG")

            global_state['editing_state'] = 'add_points'

            yield (
                global_state,
                0,  # reset step to 0 after stop.
                global_state['images']['image_show'],
                # gr.File.update(visible=True, value=fp.name),
                gr.Button.update(interactive=True),
                gr.Button.update(interactive=True),
                gr.Button.update(interactive=True),
                gr.Button.update(interactive=True),
                gr.Button.update(interactive=True),
                # latent space
                gr.Radio.update(interactive=True),
                gr.Button.update(interactive=True),
                # NOTE: disable stop button with loop finish
                gr.Button.update(interactive=False),

                # update other comps
                gr.Dropdown.update(interactive=True),
                gr.Number.update(interactive=True),
                gr.Number.update(interactive=True),
                gr.Checkbox.update(interactive=True),
                gr.Number.update(interactive=True),
            )

    form_start_btn.click(
        on_click_start,
        inputs=[global_state, form_image],
        outputs=[
            global_state,
            form_steps_number,
            form_image,
            # form_download_result_file,
            # >>> buttons
            form_reset_image,
            enable_add_points,
            enable_add_mask,
            undo_points,
            form_reset_mask_btn,
            form_latent_space,
            form_start_btn,
            form_stop_btn,
            # <<< buttonm
            # >>> inputs comps
            form_pretrained_dropdown,
            form_seed_number,
            form_lr_number,
            show_mask,
            form_lambda_number,
        ],
    )

    def on_click_stop(global_state):
        """Function to handle stop button is clicked.
        1. send a stop signal by set global_state["temporal_params"]["stop"] as True
        2. Disable Stop button
        """
        global_state["temporal_params"]["stop"] = True

        return global_state, gr.Button.update(interactive=False)

    form_stop_btn.click(on_click_stop,
                        inputs=[global_state],
                        outputs=[global_state, form_stop_btn])

    # Save Loss Curve button
    def on_click_save_loss_curve(global_state):
        """Function to generate and return loss curve file for download."""
        loss_curve_path = osp.join(osp.dirname(osp.abspath(__file__)), 'loss_curve.png')
        
        # Get loss_history from global_state - always use the latest data
        loss_history = global_state.get('loss_history', [])
        
        # Always regenerate the file with latest loss_history data
        if len(loss_history) > 0:
            try:
                plt.figure(figsize=(10, 6))
                plt.plot(range(len(loss_history)), loss_history, 'b-', linewidth=2, marker='o', markersize=4)
                plt.xlabel('Step', fontsize=12)
                plt.ylabel('Loss Motion', fontsize=12)
                plt.title('Loss Motion Curve During Drag Editing', fontsize=14, fontweight='bold')
                plt.grid(True, alpha=0.3)
                plt.tight_layout()
                # Always regenerate the file to ensure it's up-to-date
                plt.savefig(loss_curve_path, dpi=150, bbox_inches='tight')
                plt.close()
                print(f'Loss curve regenerated and saved to: {loss_curve_path} (with {len(loss_history)} steps)')
                return gr.File.update(value=loss_curve_path, visible=True, label=f"Loss Curve ({len(loss_history)} steps) - Click to download")
            except Exception as e:
                print(f'Error generating loss curve: {e}')
                return gr.File.update(value=None, visible=True, label=f"Loss Curve - Error generating: {str(e)}")
        else:
            # Remove old file if exists but no new data
            if osp.exists(loss_curve_path):
                try:
                    os.remove(loss_curve_path)
                except:
                    pass
            return gr.File.update(value=None, visible=True, label="Loss Curve - Not available. Please run drag editing first (click Start button).")
    
    form_save_loss_curve_btn.click(
        on_click_save_loss_curve,
        inputs=[global_state],
        outputs=[form_loss_curve_file],
    )

    form_draw_interval_number.change(
        partial(
            on_change_single_global_state,
            "draw_interval",
            map_transform=lambda x: int(x),
        ),
        inputs=[form_draw_interval_number, global_state],
        outputs=[global_state],
    )

    def on_click_remove_point(global_state):
        choice = global_state["curr_point"]
        del global_state["points"][choice]

        choices = list(global_state["points"].keys())

        if len(choices) > 0:
            global_state["curr_point"] = choices[0]

        return (
            gr.Dropdown.update(choices=choices, value=choices[0]),
            global_state,
        )

    # Mask
    def on_click_reset_mask(global_state):
        global_state['mask'] = np.ones(
            (
                global_state["images"]["image_raw"].size[1],
                global_state["images"]["image_raw"].size[0],
            ),
            dtype=np.uint8,
        )
        image_draw = update_image_draw(global_state['images']['image_raw'],
                                       global_state['points'],
                                       global_state['mask'],
                                       global_state['show_mask'], global_state)
        return global_state, image_draw

    form_reset_mask_btn.click(
        on_click_reset_mask,
        inputs=[global_state],
        outputs=[global_state, form_image],
    )

    # Image
    def on_click_enable_draw(global_state, image):
        """Function to start add mask mode.
        1. Preprocess mask info from last state
        2. Change editing state to add_mask
        3. Set curr image with points and mask
        """
        global_state = preprocess_mask_info(global_state, image)
        global_state['editing_state'] = 'add_mask'
        image_raw = global_state['images']['image_raw']
        image_draw = update_image_draw(image_raw, global_state['points'],
                                       global_state['mask'], True,
                                       global_state)
        return (global_state,
                gr.Image.update(value=image_draw, interactive=True))

    def on_click_remove_draw(global_state, image):
        """Function to start remove mask mode.
        1. Preprocess mask info from last state
        2. Change editing state to remove_mask
        3. Set curr image with points and mask
        """
        global_state = preprocess_mask_info(global_state, image)
        global_state['edinting_state'] = 'remove_mask'
        image_raw = global_state['images']['image_raw']
        image_draw = update_image_draw(image_raw, global_state['points'],
                                       global_state['mask'], True,
                                       global_state)
        return (global_state,
                gr.Image.update(value=image_draw, interactive=True))

    enable_add_mask.click(on_click_enable_draw,
                          inputs=[global_state, form_image],
                          outputs=[
                              global_state,
                              form_image,
                          ])

    def on_click_add_point(global_state, image: dict):
        """Function switch from add mask mode to add points mode.
        1. Updaste mask buffer if need
        2. Change global_state['editing_state'] to 'add_points'
        3. Set current image with mask
        """

        global_state = preprocess_mask_info(global_state, image)
        global_state['editing_state'] = 'add_points'
        mask = global_state['mask']
        image_raw = global_state['images']['image_raw']
        image_draw = update_image_draw(image_raw, global_state['points'], mask,
                                       global_state['show_mask'], global_state)

        return (global_state,
                gr.Image.update(value=image_draw, interactive=False))

    enable_add_points.click(on_click_add_point,
                            inputs=[global_state, form_image],
                            outputs=[global_state, form_image])

    def on_click_image(global_state, evt: gr.SelectData):
        """This function only support click for point selection
        """
        xy = evt.index
        if global_state['editing_state'] != 'add_points':
            print(f'In {global_state["editing_state"]} state. '
                  'Do not add points.')

            return global_state, global_state['images']['image_show']

        points = global_state["points"]

        point_idx = get_latest_points_pair(points)
        if point_idx is None:
            points[0] = {'start': xy, 'target': None}
            print(f'Click Image - Start - {xy}')
        elif points[point_idx].get('target', None) is None:
            points[point_idx]['target'] = xy
            print(f'Click Image - Target - {xy}')
        else:
            points[point_idx + 1] = {'start': xy, 'target': None}
            print(f'Click Image - Start - {xy}')

        image_raw = global_state['images']['image_raw']
        image_draw = update_image_draw(
            image_raw,
            global_state['points'],
            global_state['mask'],
            global_state['show_mask'],
            global_state,
        )

        return global_state, image_draw

    form_image.select(
        on_click_image,
        inputs=[global_state],
        outputs=[global_state, form_image],
    )

    def on_click_clear_points(global_state):
        """Function to handle clear all control points
        1. clear global_state['points'] (clear_state)
        2. re-init network
        2. re-draw image
        """
        clear_state(global_state, target='point')

        renderer: Renderer = global_state["renderer"]
        renderer.feat_refs = None

        image_raw = global_state['images']['image_raw']
        image_draw = update_image_draw(image_raw, {}, global_state['mask'],
                                       global_state['show_mask'], global_state)
        return global_state, image_draw

    undo_points.click(on_click_clear_points,
                      inputs=[global_state],
                      outputs=[global_state, form_image])

    def on_click_show_mask(global_state, show_mask):
        """Function to control whether show mask on image."""
        global_state['show_mask'] = show_mask

        image_raw = global_state['images']['image_raw']
        image_draw = update_image_draw(
            image_raw,
            global_state['points'],
            global_state['mask'],
            global_state['show_mask'],
            global_state,
        )
        return global_state, image_draw

    show_mask.change(
        on_click_show_mask,
        inputs=[global_state, show_mask],
        outputs=[global_state, form_image],
    )

gr.close_all()
app.queue(concurrency_count=3, max_size=20)

# Launch with error handling for share link
try:
    app.launch(share=args.share, server_name="0.0.0.0" if args.listen else "127.0.0.1")
except Exception as e:
    if args.share:
        print(f"Warning: Failed to create share link: {e}")
        print("Falling back to local mode. Use --listen to allow network access.")
        app.launch(share=False, server_name="0.0.0.0" if args.listen else "127.0.0.1")
    else:
        raise
