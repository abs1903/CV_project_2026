# LoRA 加载路径问题修复说明

## 问题描述

在运行 DragBench 评估时，遇到以下错误：

```
HFValidationError: Repo id must be in the form 'repo_name' or 'namespace/repo_name': 
'drag_bench_lora/art_work/PJC_2023-09-15-1052-01/80'
```

## 问题原因

### 1. HF_HOME 环境变量的影响

**HF_HOME 设置确实与这个错误有关系，但影响是间接的：**

- `HF_HOME` 用于指定 HuggingFace 缓存目录的位置
- 如果 `HF_HOME` 未设置或设置错误，可能导致模型加载时路径解析问题
- 但是**主要问题**是 `load_attn_procs` 方法对路径格式的处理

### 2. 路径格式问题（主要原因）

`load_attn_procs` 方法在处理路径时，会首先检查路径格式：
- 如果路径包含多个 `/`，它可能会误认为这是一个 HuggingFace repo ID（格式：`namespace/repo_name`）
- 相对路径 `drag_bench_lora/art_work/PJC_2023-09-15-1052-01/80` 会被误识别
- 需要**使用绝对路径**来避免这个问题

### 3. LoRA 文件路径不匹配

- 训练时保存路径：`drag_bench_lora/art_work/PJC_2023-09-15-1052-01/`（根据 lora_utils.py）
- 加载时尝试路径：`drag_bench_lora/art_work/PJC_2023-09-15-1052-01/80`

需要检查实际的文件保存位置。

## 解决方案

### 1. 使用绝对路径（已修复）

修改 `run_drag_diffusion.py` 中的 `run_drag` 函数，将相对路径转换为绝对路径：

```python
# 将相对路径转换为绝对路径
if not os.path.isabs(lora_path):
    lora_path = os.path.abspath(lora_path)
model.unet.load_attn_procs(lora_path)
```

### 2. 检查 LoRA 文件位置

脚本现在会自动检查两个可能的路径：
- `drag_bench_lora/{category}/{sample_name}/{lora_steps}/`
- `drag_bench_lora/{category}/{sample_name}/`

如果都找不到，会提供明确的错误信息。

### 3. HF_HOME 设置（可选）

如果需要设置 `HF_HOME`：

```bash
export HF_HOME=/path/to/your/huggingface/cache
export HF_HUB_CACHE=$HF_HOME/hub
```

或者在使用 Python 时：

```python
import os
os.environ['HF_HOME'] = '/path/to/your/huggingface/cache'
```

**注意**：设置 HF_HOME 不是必需的，但可以帮助统一管理 HuggingFace 相关文件的缓存位置。

## 验证修复

运行评估脚本后，检查：

1. LoRA 路径是否显示为绝对路径
2. 是否成功加载 LoRA 权重（没有 HFValidationError）
3. 如果路径不存在，会有明确的 FileNotFoundError

## 相关代码修改

修改的文件：
- `run_drag_diffusion.py` - 在 `run_drag` 函数中添加绝对路径转换
- `run_drag_diffusion.py` - 在主循环中添加路径检查和自动选择逻辑

## 其他注意事项

1. **网络连接**：如果无法连接到 HuggingFace，确保模型已下载到本地缓存
2. **LoRA 训练**：确保 LoRA 训练已成功完成，检查 `drag_bench_lora` 目录下是否有 `.bin` 或 `.safetensors` 文件
3. **权限问题**：确保对 LoRA 目录有读取权限
