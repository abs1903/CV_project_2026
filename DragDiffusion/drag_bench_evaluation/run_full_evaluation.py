#!/usr/bin/env python3
"""
Complete DragBench Evaluation Script for DragDiffusion

This script runs the complete evaluation pipeline:
1. Check dataset availability
2. Train LoRAs (if needed)
3. Run DragDiffusion
4. Evaluate results (LPIPS and point matching)
"""

import os
import sys
import argparse
import subprocess
from pathlib import Path

# All categories in DragBench
ALL_CATEGORIES = [
    'art_work',
    'land_scape',
    'building_city_view',
    'building_countryside_view',
    'animals',
    'human_head',
    'human_upper_body',
    'human_full_body',
    'interior_design',
    'other_objects',
]


def check_dataset(dataset_dir='drag_bench_data/DragBench'):
    """Check if DragBench dataset is properly extracted"""
    print("=" * 50)
    print("Step 1: Checking DragBench dataset...")
    print("=" * 50)
    
    dataset_path = Path(dataset_dir)
    # Convert to absolute path relative to script directory
    script_dir = Path(__file__).parent
    if not dataset_path.is_absolute():
        dataset_path = script_dir / dataset_path
    
    if not dataset_path.exists():
        print(f"ERROR: Dataset directory '{dataset_path}' not found!")
        print("\nPlease download DragBench from:")
        print("  https://github.com/Yujun-Shi/DragDiffusion/releases/download/v0.1.1/DragBench.zip")
        print(f"and extract it into: {script_dir / 'drag_bench_data' / 'DragBench'}/")
        print("\nExpected structure:")
        print("  drag_bench_data/")
        print("    └── DragBench/")
        print("        ├── animals/")
        print("        ├── art_work/")
        print("        └── ...")
        return False
    
    # Check for category directories
    found_categories = []
    for cat in ALL_CATEGORIES:
        cat_path = dataset_path / cat
        if cat_path.exists() and cat_path.is_dir():
            # Count samples in this category
            samples = list(cat_path.iterdir())
            samples = [s for s in samples if s.is_dir() and not s.name.startswith('.')]
            if samples:
                found_categories.append((cat, len(samples)))
    
    if not found_categories:
        print(f"WARNING: No category directories found in '{dataset_dir}'!")
        print("\nExpected directory structure:")
        print("  drag_bench_data/")
        for cat in ALL_CATEGORIES[:3]:
            print(f"    ├── {cat}/")
        print("    └── ...")
        return False
    
    total_samples = sum(count for _, count in found_categories)
    print(f"✓ Found {len(found_categories)} categories with {total_samples} total samples:")
    for cat, count in found_categories:
        print(f"  - {cat}: {count} samples")
    
    return True


def check_loras(lora_dir='drag_bench_lora'):
    """Check if LoRAs are already trained"""
    print("\n" + "=" * 50)
    print("Step 2: Checking LoRA training status...")
    print("=" * 50)
    
    lora_path = Path(lora_dir)
    if not lora_path.exists():
        print(f"LoRAs not found in '{lora_dir}'")
        print("Will train LoRAs in the next step.")
        return False
    
    # Check for trained LoRAs - must have actual weight files
    found_loras = 0
    for cat in ALL_CATEGORIES:
        cat_path = lora_path / cat
        if cat_path.exists():
            samples = list(cat_path.iterdir())
            samples = [s for s in samples if s.is_dir() and not s.name.startswith('.')]
            for sample_dir in samples:
                # Check if LoRA weight files exist (either in direct path or subdirectories)
                lora_files = list(sample_dir.glob("pytorch_lora_weights.*")) or \
                            list((sample_dir / "80").glob("pytorch_lora_weights.*")) if (sample_dir / "80").exists() else []
                if lora_files:
                    found_loras += 1
    
    if found_loras == 0:
        print(f"No trained LoRAs found in '{lora_dir}' (directories exist but no weight files)")
        print("Will train LoRAs in the next step.")
        return False
    
    print(f"✓ Found {found_loras} trained LoRAs with weight files")
    print("Skipping LoRA training. To retrain, delete the 'drag_bench_lora' directory.")
    return True


def run_lora_training(force=False):
    """Run LoRA training"""
    if not force and check_loras():
        return True
    
    print("\n" + "=" * 50)
    print("Step 2: Training LoRAs...")
    print("=" * 50)
    print("This may take a while depending on the number of samples...")
    
    try:
        result = subprocess.run(
            [sys.executable, 'run_lora_training.py'],
            cwd=Path(__file__).parent,
            check=True
        )
        print("✓ LoRA training completed!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"ERROR: LoRA training failed with exit code {e.returncode}")
        return False


def run_drag_diffusion(lora_steps=80, inv_strength=0.75, latent_lr=0.01, unet_feature_idx=3):
    """Run DragDiffusion on DragBench"""
    print("\n" + "=" * 50)
    print("Step 3: Running DragDiffusion on DragBench...")
    print("=" * 50)
    print(f"Parameters: lora_steps={lora_steps}, inv_strength={inv_strength}, "
          f"latent_lr={latent_lr}, unet_feature_idx={unet_feature_idx}")
    
    try:
        result = subprocess.run(
            [sys.executable, 'run_drag_diffusion.py',
             '--lora_steps', str(lora_steps),
             '--inv_strength', str(inv_strength),
             '--latent_lr', str(latent_lr),
             '--unet_feature_idx', str(unet_feature_idx)],
            cwd=Path(__file__).parent,
            check=True
        )
        
        result_dir = f"drag_diffusion_res_{lora_steps}_{inv_strength}_{latent_lr}_{unet_feature_idx}"
        if Path(result_dir).exists():
            print(f"✓ DragDiffusion completed! Results saved in '{result_dir}'")
            return result_dir
        else:
            print(f"WARNING: Expected results directory '{result_dir}' not found!")
            return None
    except subprocess.CalledProcessError as e:
        print(f"ERROR: DragDiffusion failed with exit code {e.returncode}")
        return None


def run_evaluation(result_dir):
    """Run evaluation metrics on results"""
    if not result_dir or not Path(result_dir).exists():
        print(f"ERROR: Results directory '{result_dir}' not found!")
        return False
    
    print("\n" + "=" * 50)
    print("Step 4: Evaluating results...")
    print("=" * 50)
    
    # LPIPS evaluation
    print("\n4a. Evaluating LPIPS similarity...")
    try:
        subprocess.run(
            [sys.executable, 'run_eval_similarity.py', '--eval_root', result_dir],
            cwd=Path(__file__).parent,
            check=True
        )
    except subprocess.CalledProcessError as e:
        print(f"ERROR: LPIPS evaluation failed with exit code {e.returncode}")
        return False
    
    # Point matching evaluation
    print("\n4b. Evaluating point matching distance...")
    try:
        subprocess.run(
            [sys.executable, 'run_eval_point_matching.py', '--eval_root', result_dir],
            cwd=Path(__file__).parent,
            check=True
        )
    except subprocess.CalledProcessError as e:
        print(f"ERROR: Point matching evaluation failed with exit code {e.returncode}")
        return False
    
    print("\n✓ Evaluation completed!")
    return True


def main():
    parser = argparse.ArgumentParser(description='Run complete DragBench evaluation')
    parser.add_argument('--lora_steps', type=int, default=80, help='LoRA training steps')
    parser.add_argument('--inv_strength', type=float, default=0.75, help='Inversion strength')
    parser.add_argument('--latent_lr', type=float, default=0.01, help='Latent learning rate')
    parser.add_argument('--unet_feature_idx', type=int, default=3, help='UNet feature index')
    parser.add_argument('--skip_lora', action='store_true', help='Skip LoRA training')
    parser.add_argument('--skip_drag', action='store_true', help='Skip DragDiffusion inference')
    parser.add_argument('--result_dir', type=str, default=None, 
                       help='Result directory to evaluate (if skipping drag)')
    
    args = parser.parse_args()
    
    print("\n" + "=" * 50)
    print("DragBench Evaluation for DragDiffusion")
    print("=" * 50)
    
    # Step 1: Check dataset
    if not check_dataset():
        sys.exit(1)
    
    # Step 2: Train LoRAs
    if not args.skip_lora:
        if not run_lora_training():
            sys.exit(1)
    else:
        print("\nSkipping LoRA training (--skip_lora)")
    
    # Step 3: Run DragDiffusion
    if not args.skip_drag:
        result_dir = run_drag_diffusion(
            lora_steps=args.lora_steps,
            inv_strength=args.inv_strength,
            latent_lr=args.latent_lr,
            unet_feature_idx=args.unet_feature_idx
        )
        if not result_dir:
            sys.exit(1)
    else:
        result_dir = args.result_dir
        if not result_dir:
            result_dir = f"drag_diffusion_res_{args.lora_steps}_{args.inv_strength}_{args.latent_lr}_{args.unet_feature_idx}"
        print(f"\nSkipping DragDiffusion inference (--skip_drag)")
        print(f"Will evaluate results in: {result_dir}")
    
    # Step 4: Evaluate
    if not run_evaluation(result_dir):
        sys.exit(1)
    
    print("\n" + "=" * 50)
    print("Evaluation Complete!")
    print("=" * 50)
    print(f"Results saved in: {result_dir}")
    print("Check the evaluation metrics above for LPIPS and point matching scores.")


if __name__ == '__main__':
    main()
