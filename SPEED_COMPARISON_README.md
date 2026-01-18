# 生成速度对比脚本

这个脚本用于对比DragGAN和DragDiffusion两个项目的图像生成速度性能。

## 使用方法

### 基本用法

```bash
# 运行默认测试（每种方法生成5张图像）
python speed_comparison.py

# 指定生成图像数量
python speed_comparison.py --num-images 10

# 自定义提示词（用于DragDiffusion）
python speed_comparison.py --prompt "a beautiful landscape painting"
```

### 环境配置

由于两个项目使用不同的conda环境，建议使用子进程模式：

```bash
# 使用子进程模式自动在正确的环境中运行测试
python speed_comparison.py --use-subprocess

# 指定特定的环境名称
python speed_comparison.py --use-subprocess --draggan-env stylegan3 --dragdiffusion-env dragdiff
```

### 手动环境切换模式

如果不使用子进程模式，需要手动在正确的环境中运行：

```bash
# 在DragGAN环境中测试
conda activate stylegan3
python speed_comparison.py --draggan-only --num-images 10

# 在DragDiffusion环境中测试
conda activate dragdiff
python speed_comparison.py --dragdiffusion-only --num-images 10 --prompt "your prompt here"
```

### 参数说明

- `--num-images`: 每种方法生成的图像数量（默认：5）
- `--draggan-path`: DragGAN项目路径（默认：`/home/cwh/CV_project_2026/DragGAN`）
- `--dragdiffusion-path`: DragDiffusion项目路径（默认：`/home/cwh/CV_project_2026/DragDiffusion`）
- `--draggan-env`: DragGAN使用的conda环境名称（默认：`stylegan3`）
- `--dragdiffusion-env`: DragDiffusion使用的conda环境名称（默认：`dragdiff`）
- `--prompt`: 用于DragDiffusion的提示词（默认："a realistic photo of a cat on a couch"）
- `--use-subprocess`: 是否使用子进程在不同环境中运行测试（推荐）
- `--draggan-only`: 仅运行DragGAN测试（用于子进程模式）
- `--dragdiffusion-only`: 仅运行DragDiffusion测试（用于子进程模式）

## 测试内容

### DragGAN测试
- 使用StyleGAN3模型（AFHQv2预训练权重）
- 生成512x512分辨率图像
- 使用不同的随机种子生成多张图像

### DragDiffusion测试
- 使用Stable Diffusion v1.5模型
- 生成512x512分辨率图像
- 使用50步DDIM推理
- guidance scale设为7.5
- 使用指定提示词生成图像

## 输出结果

脚本会输出以下统计信息：

1. **总生成时间**: 所有图像的生成总耗时
2. **平均每张图像时间**: 单张图像的平均生成时间
3. **每秒生成图像数**: 性能指标
4. **速度对比**: 哪个方法更快以及快多少倍

## 示例输出

```
开始生成速度对比测试
==================================================

=== 测试DragGAN生成速度 (生成5张图像) ===
使用设备: cuda
Loading networks from "https://api.ngc.nvidia.com/v2/models/nvidia/research/stylegan3/versions/1/files/stylegan3-r-afhqv2-512x512.pkl"...
开始生成5张图像...
总时间: 2.45秒
平均每张: 0.49秒
每秒生成: 2.04张

=== 测试DragDiffusion生成速度 (生成5张图像) ===
使用设备: cuda
初始化DragDiffusion pipeline...
开始生成5张图像，提示词: 'a realistic photo of a cat on a couch'
生成图像 1/5...
生成图像 1/5: 3.24秒
...
总时间: 16.87秒
平均每张: 3.37秒
每秒生成: 0.30张

============================================================
生成速度对比总结
============================================================
DragGAN (StyleGAN3):
  总时间: 2.45秒
  平均每张: 0.49秒
  每秒生成: 2.04张

DragDiffusion (Stable Diffusion):
  总时间: 16.87秒
  平均每张: 3.37秒
  每秒生成: 0.30张

DragGAN比DragDiffusion快6.79倍
```

## 注意事项

1. **环境要求**:
   - DragGAN需要在`stylegan3` conda环境中运行
   - DragDiffusion需要在`dragdiff` conda环境中运行
   - 推荐使用`--use-subprocess`参数自动处理环境切换

2. **GPU内存**: DragDiffusion需要较多GPU内存（约14GB），确保有足够的VRAM

3. **网络连接**: 首次运行时需要下载预训练模型：
   - DragGAN: StyleGAN3 AFHQv2模型
   - DragDiffusion: Stable Diffusion v1.5模型

4. **测试时间**: 完整的测试可能需要几分钟到几十分钟，取决于硬件性能

5. **子进程模式**: 使用`--use-subprocess`可以自动在正确的环境中运行测试，但需要确保conda可用

## 依赖项

确保以下依赖已安装：

### DragGAN
- PyTorch >= 2.0.0
- CUDA (推荐)
- 其他依赖见 `DragGAN/requirements.txt`

### DragDiffusion
- PyTorch >= 2.0.0
- Diffusers >= 0.24.0
- CUDA (推荐)
- 其他依赖见 `DragDiffusion/environment.yaml`