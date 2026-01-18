# LaTeX Report 使用说明

## 文件说明

- `report.tex`: LaTeX 报告主文件
- `compile_report.sh`: 编译脚本（Linux/Mac）
- `reproduction_results/`: 包含所有复现结果的图片

## 编译方法

### 方法 1: 使用编译脚本（推荐）

```bash
cd /home/cwh/CV_project_2026/DragGAN
./compile_report.sh
```

### 方法 2: 手动编译

```bash
cd /home/cwh/CV_project_2026/DragGAN
pdflatex report.tex
pdflatex report.tex  # 运行两次以确保引用正确
```

编译完成后会生成 `report.pdf` 文件。

## 报告内容

报告包含以下部分：

1. **Introduction**: DragGAN 方法介绍
2. **Experimental Setup**: 实验设置和参数
3. **Qualitative Results**: 
   - Face Editing（人脸编辑）
     - Smile Generation（微笑生成）
     - Eye Position Adjustment（眼部位置调整）
   - Animal Pose Editing（动物姿态编辑）
     - Dog Head Movement（狗头移动）
     - Lion Ear Movement（狮子耳朵移动）
     - Elephant Ear Movement（大象耳朵移动）
     - Horse Leg Movement（马腿移动）
   - Detailed Iteration Process（详细迭代过程）
4. **Observations**: 观察结果
5. **Conclusion**: 结论

## 自定义报告

### 修改作者信息

编辑 `report.tex` 第 18 行：
```latex
\author{Your Name}
```

### 添加新的结果

在相应的 section 中添加新的 figure 代码块，例如：
```latex
\begin{figure}[h]
    \centering
    \begin{subfigure}[b]{0.3\textwidth}
        \centering
        \includegraphics[width=\textwidth]{路径/到/图片.png}
        \caption{说明}
    \end{subfigure}
    \caption{图片标题}
\end{figure}
```

## 需要的 LaTeX 包

报告使用了以下 LaTeX 包（通常已在标准 TeX 发行版中）：
- `graphicx`: 插入图片
- `subcaption`: 子图支持
- `geometry`: 页面设置
- `amsmath`, `amssymb`: 数学符号
- `hyperref`: 超链接
- `booktabs`: 表格格式

如果编译时缺少包，请使用包管理器安装：
- **Ubuntu/Debian**: `sudo apt-get install texlive-latex-extra texlive-fonts-recommended`
- **Mac (MacTeX)**: 通常已包含
- **Windows (MiKTeX)**: 会自动提示安装缺失的包

## 注意事项

1. 确保所有图片路径正确（相对于 `report.tex` 的位置）
2. 图片文件名需要与代码中的路径匹配
3. 首次编译可能需要运行两次以正确处理引用和目录
