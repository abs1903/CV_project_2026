#!/usr/bin/env python3
"""
Gradio-based interactive point selector for DragGAN.
Supports seed selection, image generation, and interactive point selection.
"""

import os
import sys
import argparse
import numpy as np
import torch
import PIL.Image
import PIL.ImageDraw
import gradio as gr
import dnnlib
import legacy
from functools import partial

# Import point drawing utilities
from gradio_utils import draw_points_on_image

#----------------------------------------------------------------------------

def load_model(network_pkl):
    """Load StyleGAN model."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dtype = torch.float32
    
    with dnnlib.util.open_url(network_pkl) as f:
        G = legacy.load_network_pkl(f)['G_ema'].to(device, dtype=dtype)
    
    return G, device, dtype


def generate_image(network_pkl, seed, truncation_psi=0.7):
    """Generate an image from a seed."""
    if network_pkl is None or not os.path.exists(network_pkl):
        return None, "Please select a model checkpoint first."
    
    try:
        G, device, dtype = load_model(network_pkl)
        
        # Generate image
        label = torch.zeros([1, G.c_dim], device=device)
        z = torch.from_numpy(np.random.RandomState(seed).randn(1, G.z_dim)).to(device, dtype=dtype)
        
        img = G(z, label, truncation_psi=truncation_psi, noise_mode='const')
        img = (img.permute(0, 2, 3, 1) * 127.5 + 128).clamp(0, 255).to(torch.uint8)
        img_np = img[0].cpu().numpy()
        img_pil = PIL.Image.fromarray(img_np, 'RGB')
        
        return img_pil, f"Generated image for seed {seed}"
    except Exception as e:
        return None, f"Error: {str(e)}"


def get_selection_advice(image_type, editing_type):
    """Get advice for point selection based on image and editing type."""
    advice_dict = {
        ('face', 'smile'): {
            'title': '微笑生成 (Smile)',
            'points': ['点击嘴角或下唇中心位置（红色点）'],
            'targets': ['在起始点下方 30-50 像素处点击（蓝色点）'],
            'tips': [
                '起始点应该在嘴唇的自然位置',
                '向下移动可以生成微笑',
                '移动距离根据图像分辨率调整：512×512 图像建议 30-50 像素'
            ]
        },
        ('face', 'eye'): {
            'title': '眼部调整 (Eye Position)',
            'points': ['点击左眼中心（红色点）', '点击右眼中心（红色点）'],
            'targets': ['在起始点上方 20-40 像素处点击（蓝色点）', '同上'],
            'tips': [
                '可以同时对两只眼睛进行操作',
                '向上移动可以让眼睛向上看',
                '确保两个点在同一水平线上以获得一致的效果'
            ]
        },
        ('animal', 'head'): {
            'title': '头部移动 (Head Movement)',
            'points': ['点击头部中心或鼻子位置（红色点）'],
            'targets': ['根据方向移动 40-60 像素（蓝色点）'],
            'tips': [
                '向上移动：改变头部姿态',
                '向左/右移动：调整头部方向',
                '建议移动距离：512×512 图像 40-60 像素，1024×1024 图像 80-120 像素'
            ]
        },
        ('animal', 'ear'): {
            'title': '耳朵移动 (Ear Movement)',
            'points': ['点击左耳尖（红色点）', '点击右耳尖（红色点）'],
            'targets': ['在起始点上方 40-60 像素处点击（蓝色点）', '同上'],
            'tips': [
                '向上移动可以让耳朵竖起',
                '可以同时对两个耳朵操作',
                '确保点的位置在耳尖最明显的地方'
            ]
        },
        ('animal', 'leg'): {
            'title': '腿部移动 (Leg Movement)',
            'points': ['点击腿部关节或蹄部位置（红色点）'],
            'targets': ['向前：右侧 40-60 像素，向后：左侧 40-60 像素（蓝色点）'],
            'tips': [
                '向前移动：向右拖动（图像坐标系）',
                '向后移动：向左拖动',
                '移动距离要适中，避免产生不自然的姿态'
            ]
        }
    }
    
    key = (image_type, editing_type)
    if key in advice_dict:
        advice = advice_dict[key]
        html = f"""
        <div style="padding: 15px; background-color: #f0f8ff; border-radius: 5px; border-left: 4px solid #2196F3;">
            <h3 style="margin-top: 0; color: #1976D2;">{advice['title']}</h3>
            <p><strong>起始点位置（红色）：</strong></p>
            <ul>
                {''.join([f'<li>{p}</li>' for p in advice['points']])}
            </ul>
            <p><strong>目标点位置（蓝色）：</strong></p>
            <ul>
                {''.join([f'<li>{t}</li>' for t in advice['targets']])}
            </ul>
            <p><strong>💡 提示：</strong></p>
            <ul>
                {''.join([f'<li>{tip}</li>' for tip in advice['tips']])}
            </ul>
        </div>
        """
        return html
    else:
        return """
        <div style="padding: 15px; background-color: #fff9c4; border-radius: 5px;">
            <h3 style="margin-top: 0;">通用建议</h3>
            <ul>
                <li><strong>起始点（红色）</strong>：选择明显的特征点（如嘴角、眼睛、关节等）</li>
                <li><strong>目标点（蓝色）</strong>：根据想要的变化方向移动 30-60 像素</li>
                <li><strong>移动距离</strong>：512×512 图像建议 30-50 像素，1024×1024 建议 60-100 像素</li>
                <li><strong>避免</strong>：移动距离过小（<10 像素）或过大（>图像尺寸的 20%）</li>
            </ul>
        </div>
        """


def on_image_select(evt, current_points):
    """Handle image click to add points."""
    if evt is None:
        return current_points if current_points else {}, ""
    
    # Handle both gr.SelectData object and dict format
    if isinstance(evt, dict):
        # If evt is a dict, get index from it
        if 'index' in evt:
            index = evt['index']
        else:
            return current_points if current_points else {}, ""
    elif hasattr(evt, 'index'):
        # If evt is gr.SelectData object
        index = evt.index
    else:
        return current_points if current_points else {}, ""
    
    if index is None:
        return current_points if current_points else {}, ""
    
    # index is (row, col) = (y, x) in image coordinates
    xy = [index[0], index[1]]  # [y, x] format
    
    # Initialize if empty
    if current_points is None:
        current_points = {}
    
    # Find the latest incomplete pair
    point_idx = None
    for idx, point in current_points.items():
        if point.get('target', None) is None:
            point_idx = idx
            break
    
    if point_idx is None:
        # Start a new pair
        point_idx = len(current_points)
        current_points[point_idx] = {'start': xy, 'target': None}
        msg = f"Point pair {point_idx + 1}: Start point selected at ({xy[1]}, {xy[0]}). Click for target point..."
    else:
        # Complete the current pair
        current_points[point_idx]['target'] = xy
        msg = f"Point pair {point_idx + 1} completed! Start: ({current_points[point_idx]['start'][1]}, {current_points[point_idx]['start'][0]}), Target: ({xy[1]}, {xy[0]}). Click to start a new pair..."
    
    return current_points, msg


def update_image_with_points(image, points_dict, show_points=True):
    """Update image with drawn points."""
    if image is None:
        return None
    
    # Make sure image is PIL Image
    if not isinstance(image, PIL.Image.Image):
        return None
    
    if points_dict and len(points_dict) > 0 and show_points:
        try:
            # Use the existing draw_points_on_image function
            image_with_points = draw_points_on_image(image, points_dict, highlight_all=True)
            return image_with_points
        except Exception as e:
            print(f"Warning: Failed to draw points: {e}")
            # Return original image if drawing fails
            return image
    else:
        return image


def clear_points(current_points):
    """Clear all points."""
    return {}, "All points cleared."


def get_points_string(points_dict):
    """Convert points dict to string format for reproduce_qualitative_results.py."""
    if not points_dict:
        return "", ""
    
    points_list = []
    targets_list = []
    
    for idx, point in sorted(points_dict.items()):
        start = point.get('start')
        target = point.get('target')
        if start and target:
            points_list.append(f"{start[0]},{start[1]}")
            targets_list.append(f"{target[0]},{target[1]}")
    
    points_str = ';'.join(points_list) if points_list else ""
    targets_str = ';'.join(targets_list) if targets_list else ""
    
    return points_str, targets_str


def find_checkpoint_files(checkpoints_dir='./checkpoints'):
    """Find all .pkl checkpoint files."""
    if not os.path.exists(checkpoints_dir):
        return []
    
    checkpoints = []
    for f in sorted(os.listdir(checkpoints_dir)):
        if f.endswith('.pkl'):
            checkpoints.append(os.path.join(checkpoints_dir, f))
    
    return checkpoints


#----------------------------------------------------------------------------

def create_interface():
    """Create Gradio interface."""
    
    # Find available checkpoints
    checkpoints_dir = './checkpoints'
    checkpoint_files = find_checkpoint_files(checkpoints_dir)
    checkpoint_choices = {os.path.basename(f): f for f in checkpoint_files} if checkpoint_files else {}
    
    with gr.Blocks(title="DragGAN Interactive Point Selector") as app:
        gr.Markdown("# 🎨 DragGAN 交互式点选择工具")
        gr.Markdown("选择模型和 seed 生成图像，然后在图像上点击选择控制点（红色：起始点，蓝色：目标点）")
        
        with gr.Row():
            with gr.Column(scale=1):
                # Model selection
                model_dropdown = gr.Dropdown(
                    choices=list(checkpoint_choices.keys()),
                    label="选择模型 (Select Model)",
                    value=list(checkpoint_choices.keys())[0] if checkpoint_choices else None,
                    info="选择预训练的 StyleGAN 模型"
                )
                
                # Seed input
                seed_input = gr.Number(
                    label="随机种子 (Seed)",
                    value=42,
                    precision=0,
                    info="用于生成初始图像的随机种子"
                )
                
                # Truncation psi
                trunc_psi = gr.Slider(
                    minimum=0.1,
                    maximum=1.0,
                    value=0.7,
                    step=0.1,
                    label="Truncation Psi",
                    info="控制生成图像的多样性"
                )
                
                # Generate button
                generate_btn = gr.Button("生成图像 (Generate Image)", variant="primary")
                
                # Generation status
                gen_status = gr.Textbox(label="状态", interactive=False)
                
                # Image type and editing type for advice
                image_type = gr.Radio(
                    choices=["face", "animal"],
                    label="图像类型 (Image Type)",
                    value="face",
                    info="选择图像类型以获得针对性的建议"
                )
                
                editing_type = gr.Radio(
                    choices=["smile", "eye", "head", "ear", "leg"],
                    label="编辑类型 (Editing Type)",
                    value="smile",
                    info="选择编辑类型以获得针对性的建议"
                )
                
                # Advice display
                advice_html = gr.HTML()
                
                # Update advice when type changes
                def update_advice(img_type, edit_type):
                    return get_selection_advice(img_type, edit_type)
                
                image_type.change(update_advice, inputs=[image_type, editing_type], outputs=advice_html)
                editing_type.change(update_advice, inputs=[image_type, editing_type], outputs=advice_html)
                
                # Initial advice
                app.load(update_advice, inputs=[image_type, editing_type], outputs=advice_html)
                
            with gr.Column(scale=2):
                # Image display
                image_display = gr.Image(
                    label="生成的图像 (Generated Image)",
                    type="pil",
                    interactive=True,
                    height=512
                )
                
                # Points display toggle
                show_points_toggle = gr.Checkbox(
                    label="显示点 (Show Points)",
                    value=True
                )
                
                # Status message
                status_msg = gr.Textbox(
                    label="操作状态 (Status)",
                    interactive=False,
                    value="点击图像选择点：第一次点击选择起始点（红色），第二次点击选择目标点（蓝色）"
                )
                
                # Buttons
                with gr.Row():
                    clear_btn = gr.Button("清除所有点 (Clear All Points)", variant="secondary")
                    clear_last_btn = gr.Button("清除最后一对点 (Clear Last Pair)", variant="secondary")
                
                # Points output
                with gr.Accordion("生成的命令参数 (Generated Command)", open=False):
                    points_output = gr.Textbox(
                        label="--points 参数",
                        value="",
                        lines=2
                    )
                    targets_output = gr.Textbox(
                        label="--targets 参数",
                        value="",
                        lines=2
                    )
                    copy_info = gr.Markdown("复制上面的参数用于 `reproduce_qualitative_results.py` 脚本")
        
        # State to store points
        points_state = gr.State(value={})
        
        # State to store the current image
        image_state = gr.State(value=None)
        
        # Event handlers
        def on_generate_click(model_name, seed, trunc):
            if not model_name or model_name not in checkpoint_choices:
                return None, "请先选择模型", {}, None
            
            model_path = checkpoint_choices[model_name]
            img, msg = generate_image(model_path, int(seed), trunc)
            return img, msg, {}, img  # Clear points when generating new image, and update image_state
        
        generate_btn.click(
            on_generate_click,
            inputs=[model_dropdown, seed_input, trunc_psi],
            outputs=[image_display, gen_status, points_state, image_state]
        )
        
        # Sync image_state whenever image_display changes
        def sync_image_state(img):
            return img
        
        image_display.change(
            sync_image_state,
            inputs=[image_display],
            outputs=[image_state]
        )
        
        def on_image_click(evt: gr.SelectData, current_points, stored_image):
            # Use stored_image from state
            current_image = stored_image
            
            if current_image is None:
                return current_points if current_points else {}, "请先生成图像", "", "", gr.update(), current_image
            
            new_points, msg = on_image_select(evt, current_points)
            points_str, targets_str = get_points_string(new_points)
            updated_image = update_image_with_points(current_image, new_points, True)
            
            # Ensure we return the image (use original if update failed)
            if updated_image is None:
                updated_image = current_image
            
            return new_points, msg, points_str, targets_str, updated_image, updated_image
        
        image_display.select(
            on_image_click,
            inputs=[points_state, image_state],
            outputs=[points_state, status_msg, points_output, targets_output, image_display, image_state]
        )
        
        def on_clear_click(current_image):
            if current_image is None:
                return {}, "没有图像可清除", "", "", gr.update()
            
            empty_points = {}
            img = update_image_with_points(current_image, empty_points, True)
            if img is None:
                img = current_image
            return empty_points, "所有点已清除", "", "", img
        
        clear_btn.click(
            on_clear_click,
            inputs=[image_display],
            outputs=[points_state, status_msg, points_output, targets_output, image_display]
        )
        
        def on_clear_last_click(current_points, current_image):
            if current_image is None:
                return current_points if current_points else {}, "没有图像", "", "", gr.update()
            
            if current_points and len(current_points) > 0:
                # Remove the last complete pair or incomplete pair
                max_idx = max(current_points.keys())
                if current_points[max_idx].get('target') is None:
                    # Remove incomplete pair
                    del current_points[max_idx]
                else:
                    # Find and remove the last complete pair
                    for idx in sorted(current_points.keys(), reverse=True):
                        if current_points[idx].get('target') is not None:
                            del current_points[idx]
                            break
                
                msg = f"最后一对点已清除。剩余 {len(current_points)} 对点。"
            else:
                msg = "没有点可清除。"
            
            points_str, targets_str = get_points_string(current_points)
            img = update_image_with_points(current_image, current_points, True)
            if img is None:
                img = current_image
            return current_points, msg, points_str, targets_str, img
        
        clear_last_btn.click(
            on_clear_last_click,
            inputs=[points_state, image_display],
            outputs=[points_state, status_msg, points_output, targets_output, image_display]
        )
        
        # Update image when show_points toggle changes
        def on_toggle_change(show, points, current_image):
            if current_image is None:
                return gr.update()
            img = update_image_with_points(current_image, points, show)
            if img is None:
                img = current_image
            return img
        
        show_points_toggle.change(
            on_toggle_change,
            inputs=[show_points_toggle, points_state, image_display],
            outputs=[image_display]
        )
        
        gr.Markdown("""
        ## 使用说明
        
        1. **选择模型**：从下拉菜单中选择预训练的 StyleGAN 模型
        2. **设置 Seed**：输入随机种子（整数）
        3. **生成图像**：点击"生成图像"按钮
        4. **选择点**：
           - 在图像上第一次点击：选择起始点（红色）
           - 第二次点击：选择目标点（蓝色）
           - 重复上述步骤可添加多对点
        5. **查看参数**：展开"生成的命令参数"查看可以直接使用的 `--points` 和 `--targets` 参数
        
        ## 技巧
        
        - 根据图像类型和编辑类型选择合适的建议
        - 移动距离建议：512×512 图像 30-50 像素，1024×1024 图像 60-100 像素
        - 可以使用"清除最后一对点"来修正错误的选择
        """)
    
    return app


#----------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--share', action='store_true', help='Create public link')
    parser.add_argument('--listen', action='store_true', help='Listen on 0.0.0.0')
    parser.add_argument('--server-name', type=str, default=None, help='Server name')
    parser.add_argument('--server-port', type=int, default=7861, help='Server port')
    args = parser.parse_args()
    
    app = create_interface()
    
    app.queue(concurrency_count=3, max_size=20)
    app.launch(
        share=args.share,
        server_name="0.0.0.0" if args.listen else args.server_name,
        server_port=args.server_port
    )
