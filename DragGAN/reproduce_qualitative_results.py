#!/usr/bin/env python3
"""
Script to reproduce qualitative results from DragGAN paper.
This script generates initial images and demonstrates drag editing operations.
"""

import os
import sys
import argparse
import numpy as np
import torch
import PIL.Image
import PIL.ImageDraw
import PIL.ImageFont
import math
import dnnlib
from viz.renderer import Renderer

#----------------------------------------------------------------------------

def draw_points_and_arrows(image, points, targets, point_radius=8, arrow_width=3):
    """
    Draw red points (start), blue points (target), and arrows on image.
    
    Args:
        image: PIL Image
        points: List of start points [[y1, x1], [y2, x2], ...]
        targets: List of target points [[y1, x1], [y2, x2], ...]
        point_radius: Radius of the points
        arrow_width: Width of the arrow lines
    
    Returns:
        PIL Image with points and arrows drawn
    """
    # Convert to RGBA for drawing
    img_rgba = image.convert("RGBA")
    overlay = PIL.Image.new("RGBA", img_rgba.size, (0, 0, 0, 0))
    draw = PIL.ImageDraw.Draw(overlay)
    
    # Draw arrows and points
    for i, (point, target) in enumerate(zip(points, targets)):
        # Convert coordinates: points are [y, x] format
        p_x, p_y = int(point[1]), int(point[0])  # PIL uses (x, y)
        t_x, t_y = int(target[1]), int(target[0])
        
        # Draw arrow line (yellow/white)
        draw.line([(p_x, p_y), (t_x, t_y)], fill=(255, 255, 255, 255), width=arrow_width)
        
        # Draw arrowhead
        dx = t_x - p_x
        dy = t_y - p_y
        length = math.sqrt(dx**2 + dy**2)
        if length > 0:
            # Arrowhead size
            arrowhead_size = 12
            # Normalize direction
            dx_norm = dx / length
            dy_norm = dy / length
            # Perpendicular direction for arrowhead
            perp_x = -dy_norm
            perp_y = dx_norm
            
            # Arrowhead points
            arrow_tip = (t_x, t_y)
            arrow_base1 = (t_x - arrowhead_size * dx_norm + arrowhead_size * 0.5 * perp_x,
                          t_y - arrowhead_size * dy_norm + arrowhead_size * 0.5 * perp_y)
            arrow_base2 = (t_x - arrowhead_size * dx_norm - arrowhead_size * 0.5 * perp_x,
                          t_y - arrowhead_size * dy_norm - arrowhead_size * 0.5 * perp_y)
            
            # Draw arrowhead triangle
            draw.polygon([arrow_tip, arrow_base1, arrow_base2], fill=(255, 255, 255, 255))
        
        # Draw red point (start)
        draw.ellipse(
            [p_x - point_radius, p_y - point_radius, 
             p_x + point_radius, p_y + point_radius],
            fill=(255, 0, 0, 255)  # Red
        )
        
        # Draw blue point (target)
        draw.ellipse(
            [t_x - point_radius, t_y - point_radius,
             t_x + point_radius, t_y + point_radius],
            fill=(0, 0, 255, 255)  # Blue
        )
    
    # Composite overlay onto image
    result = PIL.Image.alpha_composite(img_rgba, overlay)
    return result.convert("RGB")

#----------------------------------------------------------------------------

def generate_initial_images(network_pkl, seeds, outdir):
    """Generate initial images using pretrained model."""
    print(f"Generating initial images with model: {network_pkl}")
    os.makedirs(outdir, exist_ok=True)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    dtype = torch.float32 if device.type == 'mps' else torch.float64
    
    import legacy
    with dnnlib.util.open_url(network_pkl) as f:
        G = legacy.load_network_pkl(f)['G_ema'].to(device, dtype=dtype)
    
    label = torch.zeros([1, G.c_dim], device=device)
    
    for seed in seeds:
        print(f"  Generating seed {seed}...")
        z = torch.from_numpy(np.random.RandomState(seed).randn(1, G.z_dim)).to(device, dtype=dtype)
        img = G(z, label, truncation_psi=0.7, noise_mode='const')
        img = (img.permute(0, 2, 3, 1) * 127.5 + 128).clamp(0, 255).to(torch.uint8)
        PIL.Image.fromarray(img[0].cpu().numpy(), 'RGB').save(f'{outdir}/seed{seed:04d}.png')
    
    print(f"Initial images saved to {outdir}")

#----------------------------------------------------------------------------

def perform_drag_editing(
    network_pkl,
    seed,
    points,
    targets,
    mask=None,
    outdir='results',
    iterations=100,
    lambda_mask=10,
    feature_idx=5,
    r1=3,
    r2=12,
    lr=0.001,
    trunc_psi=0.7
):
    """
    Perform drag editing operation.
    
    Args:
        network_pkl: Path to pretrained model
        seed: Random seed for initial generation
        points: List of handle points [[y1, x1], [y2, x2], ...]
        targets: List of target points [[y1, x1], [y2, x2], ...]
        mask: Optional mask tensor (None for no mask)
        outdir: Output directory
        iterations: Number of optimization iterations
        lambda_mask: Weight for mask regularization
        feature_idx: Feature layer index for motion supervision
        r1: Radius for motion supervision
        r2: Radius for point tracking
        lr: Learning rate
        trunc_psi: Truncation psi for generation
    """
    os.makedirs(outdir, exist_ok=True)
    
    print(f"Performing drag editing:")
    print(f"  Model: {network_pkl}")
    print(f"  Seed: {seed}")
    print(f"  Points: {points}")
    print(f"  Targets: {targets}")
    print(f"  Iterations: {iterations}")
    
    renderer = Renderer(disable_timing=True)
    
    # First, initialize the network
    res_init = renderer.render(
        pkl=network_pkl,
        w0_seed=seed,
        w_load=None,
        w_plus=True,
        noise_mode='const',
        trunc_psi=trunc_psi,
        reset_w=True,
        is_drag=False,
        to_pil=True
    )
    
    if 'error' in res_init:
        print(f"Error generating initial image: {res_init.error}")
        return
    
    # Save initial image with points and arrows
    init_img_path = os.path.join(outdir, f'seed{seed:04d}_initial.png')
    init_img_with_points = draw_points_and_arrows(res_init.image, points, targets)
    init_img_with_points.save(init_img_path)
    print(f"  Saved initial image: {init_img_path}")
    
    # Convert mask if provided
    mask_tensor = None
    if mask is not None:
        if isinstance(mask, np.ndarray):
            mask_tensor = torch.from_numpy(mask).float()
        else:
            mask_tensor = mask
    
    # Perform drag iterations
    current_points = [[p[0], p[1]] for p in points]  # Copy points
    images = [res_init.image]
    
    print("  Starting drag iterations...")
    reset_points = True
    for i in range(iterations):
        res = renderer.render(
            pkl=network_pkl,
            w0_seed=seed,
            w_load=None,
            w_plus=True,
            noise_mode='const',
            trunc_psi=trunc_psi,
            reset_w=False,
            points=current_points,
            targets=targets,
            mask=mask_tensor,
            lambda_mask=lambda_mask,
            feature_idx=feature_idx,
            r1=r1,
            r2=r2,
            is_drag=True,
            reset=reset_points,
            to_pil=True
        )
        reset_points = False  # Only reset on first iteration
        
        if 'error' in res:
            print(f"  Error at iteration {i}: {res.error}")
            break
        
        # Update current points
        if 'points' in res:
            current_points = res.points
        
        # Save every 10th iteration with points and arrows
        if (i + 1) % 10 == 0 or i == 0:
            img_path = os.path.join(outdir, f'seed{seed:04d}_iter{i+1:03d}.png')
            img_with_points = draw_points_and_arrows(res.image, current_points, targets)
            img_with_points.save(img_path)
            print(f"  Iteration {i+1}/{iterations}: points={current_points}")
        
        # Check if stopped
        if 'stop' in res and res.stop:
            print(f"  Stopped early at iteration {i+1} (target reached)")
            break
        
        images.append(res.image)
    
    # Save final result with points and arrows
    final_img_path = os.path.join(outdir, f'seed{seed:04d}_final.png')
    final_img_with_points = draw_points_and_arrows(res.image, current_points, targets)
    final_img_with_points.save(final_img_path)
    print(f"  Saved final image: {final_img_path}")
    
    return images

#----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='Reproduce DragGAN qualitative results')
    parser.add_argument('--network', type=str, required=True, help='Path to pretrained model (.pkl)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--outdir', type=str, default='results', help='Output directory')
    parser.add_argument('--iterations', type=int, default=100, help='Number of optimization iterations')
    parser.add_argument('--points', type=str, help='Handle points as "y1,x1;y2,x2;..." (in normalized 0-512 coordinates)')
    parser.add_argument('--targets', type=str, help='Target points as "y1,x1;y2,x2;..." (in normalized 0-512 coordinates)')
    parser.add_argument('--preset', type=str, choices=['face_smile', 'face_eye', 'cat_ear', 'dog_head', 'horse_leg'], 
                       help='Use preset point/target configurations')
    
    args = parser.parse_args()
    
    # Preset configurations for common editing operations
    # Note: Points are in [y, x] format (row, col)
    presets = {
        'face_smile': {
            'points': [[256, 256]],  # Mouth center (approximate for 512x512)
            'targets': [[256, 290]],  # Move mouth down (smile) - increased distance from 14 to 34 pixels
        },
        'face_eye': {
            'points': [[180, 220], [180, 292]],  # Left and right eye centers
            'targets': [[160, 220], [160, 292]],  # Move eyes up - increased distance from 5 to 20 pixels
        },
        'cat_ear': {
            'points': [[120, 200], [120, 312]],  # Cat ear tips
            'targets': [[80, 200], [80, 312]],  # Move ears up - increased distance from 20 to 40 pixels
        },
        'dog_head': {
            'points': [[180, 256]],  # Head center
            'targets': [[140, 256]],  # Move head up - increased distance from 20 to 40 pixels
        },
        'horse_leg': {
            'points': [[400, 200]],  # Front leg position
            'targets': [[420, 240]],  # Move leg forward and right - increased distance and added diagonal movement
        }
    }
    
    if args.preset:
        if args.preset not in presets:
            print(f"Unknown preset: {args.preset}")
            sys.exit(1)
        points = presets[args.preset]['points']
        targets = presets[args.preset]['targets']
        print(f"Using preset: {args.preset}")
    elif args.points and args.targets:
        # Parse points and targets from strings
        points = [[int(p.split(',')[0]), int(p.split(',')[1])] for p in args.points.split(';')]
        targets = [[int(t.split(',')[0]), int(t.split(',')[1])] for t in args.targets.split(';')]
    else:
        print("Error: Either --preset or both --points and --targets must be specified")
        parser.print_help()
        sys.exit(1)
    
    # Perform drag editing
    images = perform_drag_editing(
        network_pkl=args.network,
        seed=args.seed,
        points=points,
        targets=targets,
        outdir=args.outdir,
        iterations=args.iterations
    )
    
    print(f"\nResults saved to: {args.outdir}")

#----------------------------------------------------------------------------

if __name__ == "__main__":
    main()
