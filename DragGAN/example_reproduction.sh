#!/bin/bash
# Example script to reproduce DragGAN qualitative results
# Make sure you have activated the conda environment first:
#   conda activate stylegan3

set -e  # Exit on error

echo "=========================================="
echo "DragGAN Qualitative Results Reproduction"
echo "=========================================="

# Check if models exist
if [ ! -f "checkpoints/stylegan2-ffhq-512x512.pkl" ]; then
    echo "Warning: Model checkpoints not found. Downloading..."
    python scripts/download_model.py
fi

# Create output directories
mkdir -p reproduction_results

echo ""
echo "Step 1: Generate initial images"
echo "--------------------------------"
python gen_images.py \
    --network=checkpoints/stylegan2-ffhq-512x512.pkl \
    --seeds=42,43,44 \
    --outdir=reproduction_results/initial_images/ffhq

echo ""
echo "Step 2: Perform drag editing (Face smile example)"
echo "--------------------------------------------------"
python reproduce_qualitative_results.py \
    --network=checkpoints/stylegan2-ffhq-512x512.pkl \
    --seed=42 \
    --preset=face_smile \
    --outdir=reproduction_results/ffhq_smile \
    --iterations=100

echo ""
echo "Step 3: Perform drag editing (Face eye example)"
echo "------------------------------------------------"
python reproduce_qualitative_results.py \
    --network=checkpoints/stylegan2-ffhq-512x512.pkl \
    --seed=43 \
    --preset=face_eye \
    --outdir=reproduction_results/ffhq_eye \
    --iterations=100

# If you have animal models, uncomment these:
# echo ""
# echo "Step 4: Cat ear editing"
# echo "------------------------"
# python reproduce_qualitative_results.py \
#     --network=checkpoints/stylegan2-afhqcat-512x512.pkl \
#     --seed=44 \
#     --preset=cat_ear \
#     --outdir=reproduction_results/cat_ear \
#     --iterations=100

echo ""
echo "=========================================="
echo "Reproduction complete!"
echo "Results are in: reproduction_results/"
echo "=========================================="
