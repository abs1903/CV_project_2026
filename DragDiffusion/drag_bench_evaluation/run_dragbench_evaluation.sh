#!/bin/bash

# DragBench Evaluation Script for DragDiffusion
# This script runs the complete evaluation pipeline on DragBench

set -e  # Exit on error

EVAL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$EVAL_DIR"

echo "========================================="
echo "DragBench Evaluation for DragDiffusion"
echo "========================================="

# Step 1: Check if dataset exists
echo ""
echo "Step 1: Checking DragBench dataset..."
if [ ! -d "drag_bench_data/DragBench" ] || [ -z "$(ls -A drag_bench_data/DragBench/*/ 2>/dev/null)" ]; then
    echo "ERROR: DragBench dataset not found!"
    echo "Please download DragBench from:"
    echo "  https://github.com/Yujun-Shi/DragDiffusion/releases/download/v0.1.1/DragBench.zip"
    echo "and extract it into: $EVAL_DIR/drag_bench_data/DragBench/"
    echo ""
    echo "The directory structure should look like:"
    echo "  drag_bench_data/"
    echo "    └── DragBench/"
    echo "        ├── animals/"
    echo "        ├── art_work/"
    echo "        ├── building_city_view/"
    echo "        └── ..."
    exit 1
fi

# Count samples
SAMPLE_COUNT=$(find drag_bench_data/DragBench -type f -name "original_image.png" 2>/dev/null | wc -l)
echo "Found $SAMPLE_COUNT samples in DragBench dataset"

# Step 2: Train LoRAs (if not already done)
echo ""
echo "Step 2: Training LoRAs..."
if [ ! -d "drag_bench_lora" ] || [ -z "$(ls -A drag_bench_lora/*/ 2>/dev/null)" ]; then
    echo "LoRAs not found. Starting LoRA training..."
    echo "This may take a while..."
    python run_lora_training.py
else
    echo "LoRAs already exist. Skipping training."
    echo "To retrain, delete the 'drag_bench_lora' directory and run again."
fi

# Step 3: Run DragDiffusion
echo ""
echo "Step 3: Running DragDiffusion on DragBench..."
echo "Using default parameters: lora_steps=80, inv_strength=0.75, latent_lr=0.01, unet_feature_idx=3"
python run_drag_diffusion.py \
    --lora_steps 80 \
    --inv_strength 0.75 \
    --latent_lr 0.01 \
    --unet_feature_idx 3

# Step 4: Evaluate results
echo ""
echo "Step 4: Evaluating results..."
RESULT_DIR="drag_diffusion_res_80_0.75_0.01_3"

if [ ! -d "$RESULT_DIR" ]; then
    echo "ERROR: Results directory $RESULT_DIR not found!"
    exit 1
fi

echo ""
echo "4a. Evaluating LPIPS similarity..."
python run_eval_similarity.py --eval_root "$RESULT_DIR"

echo ""
echo "4b. Evaluating point matching distance..."
python run_eval_point_matching.py --eval_root "$RESULT_DIR"

echo ""
echo "========================================="
echo "Evaluation Complete!"
echo "========================================="
echo "Results saved in: $RESULT_DIR"
echo "Check the evaluation metrics above."
