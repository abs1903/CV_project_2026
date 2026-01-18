#!/usr/bin/env python3
"""
Comprehensive script to reproduce multiple qualitative results from DragGAN paper.
This script runs multiple test cases covering different editing scenarios.
"""

import os
import sys
import subprocess
import argparse

#----------------------------------------------------------------------------

def run_case(model, seed, preset, outdir_base='results', iterations=100):
    """Run a single drag editing case."""
    outdir = os.path.join(outdir_base, f"{os.path.basename(model).replace('.pkl', '')}_seed{seed}_{preset}")
    cmd = [
        sys.executable, 'reproduce_qualitative_results.py',
        '--network', model,
        '--seed', str(seed),
        '--preset', preset,
        '--outdir', outdir,
        '--iterations', str(iterations)
    ]
    print(f"\n{'='*60}")
    print(f"Running case: {preset} with {os.path.basename(model)}, seed {seed}")
    print(f"{'='*60}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    print(result.stdout)
    if result.stderr:
        print("STDERR:", result.stderr)
    if result.returncode != 0:
        print(f"ERROR: Case failed with return code {result.returncode}")
    return result.returncode == 0

#----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='Run comprehensive DragGAN reproduction tests')
    parser.add_argument('--checkpoints-dir', type=str, default='checkpoints', 
                       help='Directory containing model checkpoints')
    parser.add_argument('--outdir', type=str, default='reproduction_results',
                       help='Base output directory for all results')
    parser.add_argument('--iterations', type=int, default=100,
                       help='Number of optimization iterations per case')
    parser.add_argument('--cases', type=str, nargs='+',
                       choices=['face', 'animals', 'all'],
                       default=['all'],
                       help='Which test cases to run')
    
    args = parser.parse_args()
    
    # Find available models
    checkpoints_dir = args.checkpoints_dir
    models = []
    if os.path.exists(checkpoints_dir):
        for f in os.listdir(checkpoints_dir):
            if f.endswith('.pkl'):
                models.append(os.path.join(checkpoints_dir, f))
    
    if not models:
        print(f"Error: No .pkl model files found in {checkpoints_dir}")
        print("Please download models first using: python scripts/download_model.py")
        sys.exit(1)
    
    print(f"Found {len(models)} model(s):")
    for m in models:
        print(f"  - {m}")
    
    # Define test cases based on model type
    test_cases = []
    
    if 'all' in args.cases or 'face' in args.cases:
        # Face editing cases (for FFHQ models)
        face_models = [m for m in models if 'ffhq' in os.path.basename(m).lower() or 'human' in os.path.basename(m).lower()]
        for model in face_models:
            test_cases.append((model, 42, 'face_smile'))
            test_cases.append((model, 43, 'face_eye'))
    
    if 'all' in args.cases or 'animals' in args.cases:
        # Animal editing cases
        cat_models = [m for m in models if 'cat' in os.path.basename(m).lower()]
        for model in cat_models:
            test_cases.append((model, 44, 'cat_ear'))
        
        dog_models = [m for m in models if 'dog' in os.path.basename(m).lower()]
        for model in dog_models:
            test_cases.append((model, 45, 'dog_head'))
        
        horse_models = [m for m in models if 'horse' in os.path.basename(m).lower()]
        for model in horse_models:
            test_cases.append((model, 46, 'horse_leg'))
        
        # Generic animal models
        animal_models = [m for m in models if any(animal in os.path.basename(m).lower() 
                                                  for animal in ['lion', 'elephant', 'horse'])]
        for model in animal_models:
            test_cases.append((model, 47, 'cat_ear'))  # Use generic preset
    
    if not test_cases:
        print("Warning: No test cases matched the available models")
        print("Running basic test with first available model...")
        test_cases = [(models[0], 42, 'face_smile')]
    
    print(f"\nWill run {len(test_cases)} test case(s)")
    
    # Run all test cases
    os.makedirs(args.outdir, exist_ok=True)
    success_count = 0
    failed_cases = []
    
    for model, seed, preset in test_cases:
        if run_case(model, seed, preset, args.outdir, args.iterations):
            success_count += 1
        else:
            failed_cases.append((model, seed, preset))
    
    # Summary
    print(f"\n{'='*60}")
    print(f"SUMMARY")
    print(f"{'='*60}")
    print(f"Total cases: {len(test_cases)}")
    print(f"Successful: {success_count}")
    print(f"Failed: {len(failed_cases)}")
    if failed_cases:
        print("\nFailed cases:")
        for model, seed, preset in failed_cases:
            print(f"  - {preset} with {os.path.basename(model)}, seed {seed}")
    print(f"\nResults saved to: {args.outdir}")

#----------------------------------------------------------------------------

if __name__ == "__main__":
    main()
