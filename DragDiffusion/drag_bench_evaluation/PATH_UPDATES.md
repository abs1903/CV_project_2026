# DragBench 路径修改说明

## 问题描述

DragBench数据集的实际路径是 `drag_bench_data/DragBench/`，但原始脚本中使用的是 `drag_bench_data/`。这导致脚本无法正确找到数据集。

## 修改内容

所有相关脚本的数据集路径已从 `drag_bench_data` 更新为 `drag_bench_data/DragBench`：

### 1. `run_lora_training.py`
- **修改位置**: 第55行
- **修改内容**: `root_dir = 'drag_bench_data'` → `root_dir = 'drag_bench_data/DragBench'`

### 2. `run_drag_diffusion.py`
- **修改位置**: 第227行
- **修改内容**: `root_dir = 'drag_bench_data'` → `root_dir = 'drag_bench_data/DragBench'`

### 3. `run_eval_similarity.py`
- **修改位置**: 第68行
- **修改内容**: `original_img_root = 'drag_bench_data/'` → `original_img_root = 'drag_bench_data/DragBench/'`

### 4. `run_eval_point_matching.py`
- **修改位置**: 第60行
- **修改内容**: `original_img_root = 'drag_bench_data/'` → `original_img_root = 'drag_bench_data/DragBench/'`

### 5. `run_full_evaluation.py`
- **修改位置**: 
  - `check_dataset()` 函数默认参数
  - 路径检查逻辑优化
- **修改内容**: 更新默认数据集路径，并改进路径检查逻辑

### 6. `run_dragbench_evaluation.sh`
- **修改位置**: 数据集检查部分
- **修改内容**: 更新数据集路径检查和样本计数命令

### 7. `EVALUATION_GUIDE.md`
- **修改位置**: 数据集结构说明部分
- **修改内容**: 更新文档中的目录结构示例

## 数据集结构

修改后的正确数据集结构：

```
drag_bench_data/
  └── DragBench/
      ├── animals/
      │   └── [sample_name]/
      │       ├── original_image.png
      │       └── meta_data.pkl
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

## 验证结果

运行 `run_full_evaluation.py` 的数据集检查功能，成功识别：
- ✓ 10个类别
- ✓ 205个样本

## 使用说明

所有脚本现在可以直接使用，无需额外配置。运行：

```bash
cd /home/cwh/CV_project_2026/DragDiffusion/drag_bench_evaluation
python run_full_evaluation.py
```

或使用bash脚本：

```bash
bash run_dragbench_evaluation.sh
```

## 注意事项

1. 确保数据集位于 `drag_bench_data/DragBench/` 目录下
2. 所有脚本会自动使用更新后的路径
3. 如果数据集路径不同，需要手动修改脚本中的路径变量
