# DragBench Evaluation Guide for DragDiffusion

本指南将帮助您在DragBench数据集上测试DragDiffusion。

## 前置要求

1. **数据集**: DragBench数据集需要先下载并解压
2. **环境**: 确保已激活DragDiffusion的conda环境 (`dragdiff`)
3. **GPU**: 需要NVIDIA GPU（建议至少14GB显存）

## 快速开始

### 方法1: 使用完整评估脚本（推荐）

```bash
cd /home/cwh/CV_project_2026/DragDiffusion/drag_bench_evaluation
python run_full_evaluation.py
```

这个脚本会自动执行所有步骤：
1. 检查数据集
2. 训练LoRA（如果尚未训练）
3. 运行DragDiffusion
4. 评估结果

### 方法2: 使用Bash脚本

```bash
cd /home/cwh/CV_project_2026/DragDiffusion/drag_bench_evaluation
bash run_dragbench_evaluation.sh
```

### 方法3: 手动执行各个步骤

#### 步骤1: 下载并解压DragBench数据集

如果数据集尚未下载：

```bash
cd /home/cwh/CV_project_2026/DragDiffusion/drag_bench_evaluation
# 下载数据集
wget https://github.com/Yujun-Shi/DragDiffusion/releases/download/v0.1.1/DragBench.zip
# 解压到drag_bench_data/DragBench目录
unzip DragBench.zip -d drag_bench_data
# 注意：解压后会自动创建DragBench目录
```

数据集结构应该是：
```
drag_bench_data/
  └── DragBench/
      ├── animals/
      ├── art_work/
      ├── building_city_view/
      ├── building_countryside_view/
      ├── human_head/
      ├── human_upper_body/
      ├── human_full_body/
      ├── interior_design/
      ├── land_scape/
      └── other_objects/
```

**注意**: 数据集在 `drag_bench_data/DragBench/` 目录下，所有脚本已更新以使用正确的路径。

#### 步骤2: 训练LoRA

为DragBench中的每张图像训练LoRA：

```bash
python run_lora_training.py
```

训练后的LoRA将保存在 `drag_bench_lora/` 目录。

**注意**: 这可能需要较长时间，取决于数据集大小。

#### 步骤3: 运行DragDiffusion

使用默认参数运行：

```bash
python run_drag_diffusion.py \
    --lora_steps 80 \
    --inv_strength 0.75 \
    --latent_lr 0.01 \
    --unet_feature_idx 3
```

**参数说明**:
- `--lora_steps`: LoRA训练步数（应与步骤2中使用的步数一致）
- `--inv_strength`: 反转强度 (0.0-1.0)
- `--latent_lr`: 潜在空间学习率
- `--unet_feature_idx`: UNet特征索引

结果将保存在 `drag_diffusion_res_80_0.75_0.01_3/` 目录。

#### 步骤4: 评估结果

**4a. LPIPS相似度评估**:
```bash
python run_eval_similarity.py --eval_root drag_diffusion_res_80_0.75_0.01_3
```

这将计算：
- LPIPS分数（越低越好，表示原始图像和编辑后图像更相似）
- CLIP相似度（越高越好）

**4b. 点匹配距离评估**:
```bash
python run_eval_point_matching.py --eval_root drag_diffusion_res_80_0.75_0.01_3
```

这将计算目标点和最终拖拽点之间的平均距离（越低越好）。

## 自定义参数

如果需要使用不同的参数，可以修改命令行参数：

```bash
python run_full_evaluation.py \
    --lora_steps 100 \
    --inv_strength 0.8 \
    --latent_lr 0.015 \
    --unet_feature_idx 2
```

## 跳过某些步骤

如果LoRA已经训练好：

```bash
python run_full_evaluation.py --skip_lora
```

如果只需要评估已有结果：

```bash
python run_full_evaluation.py --skip_lora --skip_drag --result_dir drag_diffusion_res_80_0.75_0.01_3
```

## 常见问题

### 1. 数据集未找到
确保已下载并解压DragBench数据集到 `drag_bench_data/` 目录。

### 2. LoRA训练失败
- 检查GPU显存是否足够（建议至少14GB）
- 检查模型路径是否正确（默认使用 `runwayml/stable-diffusion-v1-5`）

### 3. 评估脚本失败
- 确保结果目录存在且包含所有类别
- 检查是否有CUDA错误（可能需要调整batch size或使用CPU）

### 4. 显存不足
可以在代码中减小batch size，或者使用更小的模型。

## 评估指标说明

- **LPIPS**: 衡量图像感知相似度的指标，值越低表示编辑后图像与原始图像越相似
- **CLIP相似度**: 使用CLIP模型计算的特征相似度，值越高越好
- **点匹配距离**: 目标点与最终拖拽点位置之间的距离（像素），值越低表示拖拽精度越高

## 结果目录结构

运行完成后，结果目录结构如下：

```
drag_diffusion_res_80_0.75_0.01_3/
  ├── animals/
  │   └── [sample_name]/
  │       └── dragged_image.png
  ├── art_work/
  └── ...
```

每个样本目录中包含 `dragged_image.png`，这是编辑后的图像。
