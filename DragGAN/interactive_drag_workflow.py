#!/usr/bin/env python3
"""
Interactive workflow script for DragGAN editing.
This script integrates image generation, point selection, and drag editing.
"""

import os
import sys
import subprocess
import argparse
import tempfile

def generate_initial_image(network_pkl, seed, outdir):
    """Generate initial image."""
    print(f"\n{'='*60}")
    print("Step 1: Generating initial image...")
    print(f"{'='*60}")
    
    os.makedirs(outdir, exist_ok=True)
    
    cmd = [
        sys.executable, 'gen_images.py',
        '--network', network_pkl,
        '--seeds', str(seed),
        '--outdir', outdir
    ]
    
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print("Error: Failed to generate initial image")
        return None
    
    image_path = os.path.join(outdir, f'seed{seed:04d}.png')
    if os.path.exists(image_path):
        print(f"✓ Initial image saved: {image_path}")
        return image_path
    else:
        print(f"Error: Generated image not found: {image_path}")
        return None


def select_points_interactive(image_path):
    """Interactive point selection."""
    print(f"\n{'='*60}")
    print("Step 2: Interactive point selection")
    print(f"{'='*60}")
    print("A window will open. Click to select points:")
    print("  - First click: Start point (red)")
    print("  - Second click: Target point (blue)")
    print("  - Click 'Done' when finished")
    print(f"{'='*60}\n")
    
    # Create temporary file for points
    temp_file = tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False)
    temp_file.close()
    
    cmd = [sys.executable, 'interactive_point_selector.py', image_path, '--output', temp_file.name]
    
    result = subprocess.run(cmd)
    
    if result.returncode != 0:
        print("Error: Point selection cancelled or failed")
        os.unlink(temp_file.name)
        return None, None
    
    # Read points from file
    try:
        with open(temp_file.name, 'r') as f:
            content = f.read()
            # Parse points and targets from the file
            # Format: points = [[y1, x1], [y2, x2]]
            #         targets = [[y1, x1], [y2, x2]]
            points = None
            targets = None
            
            for line in content.split('\n'):
                if line.strip().startswith('points ='):
                    points_str = line.split('=', 1)[1].strip()
                    points = eval(points_str)
                elif line.strip().startswith('targets ='):
                    targets_str = line.split('=', 1)[1].strip()
                    targets = eval(targets_str)
            
            os.unlink(temp_file.name)
            
            if points and targets:
                print(f"\n✓ Selected {len(points)} point pair(s)")
                return points, targets
            else:
                print("Error: Failed to parse points from selection")
                return None, None
                
    except Exception as e:
        print(f"Error reading points: {e}")
        if os.path.exists(temp_file.name):
            os.unlink(temp_file.name)
        return None, None


def perform_drag_editing(network_pkl, seed, points, targets, outdir, iterations):
    """Perform drag editing."""
    print(f"\n{'='*60}")
    print("Step 3: Performing drag editing...")
    print(f"{'='*60}")
    
    # Convert points to string format
    points_str = ';'.join([f'{p[0]},{p[1]}' for p in points])
    targets_str = ';'.join([f'{t[0]},{t[1]}' for t in targets])
    
    cmd = [
        sys.executable, 'reproduce_qualitative_results.py',
        '--network', network_pkl,
        '--seed', str(seed),
        '--points', points_str,
        '--targets', targets_str,
        '--outdir', outdir,
        '--iterations', str(iterations)
    ]
    
    result = subprocess.run(cmd)
    
    if result.returncode == 0:
        print(f"\n✓ Drag editing completed!")
        print(f"Results saved to: {outdir}")
        return True
    else:
        print("Error: Drag editing failed")
        return False


def main():
    parser = argparse.ArgumentParser(
        description='Interactive workflow for DragGAN editing',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example usage:
  # Full workflow: generate, select points, edit
  python interactive_drag_workflow.py \\
      --network=checkpoints/stylegan_human_v2_512.pkl \\
      --seed=42
  
  # Skip image generation (use existing image)
  python interactive_drag_workflow.py \\
      --network=checkpoints/stylegan_human_v2_512.pkl \\
      --seed=42 \\
      --skip-generation \\
      --initial-image=initial_images/seed0042.png
        """
    )
    
    parser.add_argument('--network', type=str, required=True,
                       help='Path to pretrained model (.pkl)')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for generation')
    parser.add_argument('--outdir', type=str, default='interactive_results',
                       help='Output directory for results')
    parser.add_argument('--iterations', type=int, default=100,
                       help='Number of optimization iterations')
    parser.add_argument('--initial-image', type=str, default=None,
                       help='Path to existing initial image (skip generation if provided)')
    parser.add_argument('--skip-generation', action='store_true',
                       help='Skip image generation step')
    parser.add_argument('--initial-image-dir', type=str, default='initial_images',
                       help='Directory for initial images (if generating)')
    
    args = parser.parse_args()
    
    # Step 1: Generate or locate initial image
    if args.initial_image:
        image_path = args.initial_image
        if not os.path.exists(image_path):
            print(f"Error: Initial image not found: {image_path}")
            sys.exit(1)
        print(f"Using existing image: {image_path}")
    elif not args.skip_generation:
        image_path = generate_initial_image(
            args.network,
            args.seed,
            args.initial_image_dir
        )
        if image_path is None:
            sys.exit(1)
    else:
        # Try to find existing image
        image_path = os.path.join(args.initial_image_dir, f'seed{args.seed:04d}.png')
        if not os.path.exists(image_path):
            print(f"Error: Image not found and generation skipped: {image_path}")
            print("Please provide --initial-image or run without --skip-generation")
            sys.exit(1)
        print(f"Using existing image: {image_path}")
    
    # Step 2: Interactive point selection
    points, targets = select_points_interactive(image_path)
    if points is None or targets is None:
        print("Point selection cancelled or failed. Exiting.")
        sys.exit(1)
    
    # Step 3: Perform drag editing
    success = perform_drag_editing(
        args.network,
        args.seed,
        points,
        targets,
        args.outdir,
        args.iterations
    )
    
    if success:
        print(f"\n{'='*60}")
        print("✓ Workflow completed successfully!")
        print(f"{'='*60}")
        print(f"\nCheck results in: {args.outdir}")
    else:
        sys.exit(1)


if __name__ == "__main__":
    main()
