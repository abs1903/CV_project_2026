# DragGAN 定性结果复现指南

本指南帮助您复现 DragGAN 论文中的定性结果（Qualitative Results）。

## 快速开始

### 1. 生成初始图像

使用 `gen_images.py` 生成用于编辑的初始图像：

```bash
# 生成人脸图像
python gen_images.py \
    --network=checkpoints/stylegan2-ffhq-512x512.pkl \
    --seeds=42,43,44,45 \
    --outdir=initial_images/ffhq

# 生成猫的图像
python gen_images.py \
    --network=checkpoints/stylegan2-afhqcat-512x512.pkl \
    --seeds=46,47,48 \
    --outdir=initial_images/cats

# 生成狗的图像
python gen_images.py \
    --network=checkpoints/stylegan2_dogs_1024_pytorch.pkl \
    --seeds=49,50,51 \
    --outdir=initial_images/dogs
```

### 2. 使用交互式 GUI 进行拖拽编辑

#### 方法 A: Gradio 界面（推荐，跨平台）

```bash
python visualizer_drag_gradio.py
```

然后在浏览器中打开显示的链接，使用图形界面进行拖拽编辑。

#### 方法 B: OpenGL GUI（Linux/Windows）

```bash
sh scripts/gui.sh
```

### 3. 使用自动化脚本进行批量复现

```bash
# 运行单个编辑案例
python reproduce_qualitative_results.py \
    --network=checkpoints/stylegan2-ffhq-512x512.pkl \
    --seed=42 \
    --preset=face_smile \
    --outdir=results/ffhq_smile \
    --iterations=100

# 运行所有测试案例
python run_reproduction.py \
    --checkpoints-dir=checkpoints \
    --outdir=reproduction_results \
    --iterations=100
```

## 可用的预设编辑操作

脚本中包含了以下预设操作：

- `face_smile`: 让人脸微笑（移动嘴巴位置）
- `face_eye`: 调整眼睛位置
- `cat_ear`: 移动猫的耳朵
- `dog_head`: 移动狗的头部
- `horse_leg`: 移动马的腿部

## 自定义编辑操作

您可以指定自定义的控制点和目标点：

```bash
python reproduce_qualitative_results.py \
    --network=checkpoints/stylegan2-ffhq-512x512.pkl \
    --seed=42 \
    --points="256,256" \
    --targets="256,270" \
    --outdir=results/custom
```

坐标格式：`y1,x1;y2,x2;...` (像素坐标，基于 512x512 图像)

## 论文中的主要定性结果

### 1. 人脸编辑
- **微笑/表情变化**: 通过移动嘴角位置
- **眼部调整**: 调整眼睛方向和位置
- **头部姿态**: 改变头部角度和位置

### 2. 动物姿态编辑
- **猫**: 耳朵位置、头部方向
- **狗**: 头部姿态、身体位置
- **马**: 腿部位置、身体姿态

### 3. 物体变形
- **车辆**: 车灯位置、车身形状
- **家具**: 位置和形状调整

### 4. 场景编辑
- **风景**: 树木、云朵等元素的位置

## 参数说明

- `--iterations`: 优化迭代次数（默认 100，可根据拖动距离调整）
- `--lambda_mask`: Mask 正则化权重（默认 10）
- `--feature_idx`: 用于 motion supervision 的特征层索引（默认 5）
- `--r1`: Motion supervision 的半径（默认 3）
- `--r2`: Point tracking 的搜索半径（默认 12）

## 输出结果

脚本会生成以下文件：
- `*_initial.png`: 初始生成的图像
- `*_iter*.png`: 每次迭代的图像（每 10 次迭代保存一次）
- `*_final.png`: 最终编辑后的图像

## 故障排除

1. **模型未找到**: 确保已经下载预训练模型
   ```bash
   python scripts/download_model.py
   ```

2. **GPU 内存不足**: 减小 batch size 或使用 CPU 模式

3. **编辑效果不理想**: 
   - 调整迭代次数
   - 尝试不同的控制点和目标点位置
   - 调整 lambda_mask 参数

4. **点追踪失败**: 减小拖动距离，或增加 r2 参数

## 引用

如果您在研究中使用了这些结果，请引用 DragGAN 论文：

```bibtex
@inproceedings{pan2023draggan,
    title={Drag Your GAN: Interactive Point-based Manipulation on the Generative Image Manifold},
    author={Pan, Xingang and Tewari, Ayush and Leimk{\"u}hler, Thomas and Liu, Lingjie and Meka, Abhimitra and Theobalt, Christian},
    booktitle = {ACM SIGGRAPH 2023 Conference Proceedings},
    year={2023}
}
```
