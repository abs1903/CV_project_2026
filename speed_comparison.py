#!/usr/bin/env python3
"""
生成速度对比脚本 - 对比DragGAN和DragDiffusion的图像生成性能
"""

import os
import sys
import time
import argparse
import subprocess
from typing import Dict, List, Tuple
import numpy as np

# 添加项目路径
sys.path.append('/home/cwh/CV_project_2026/DragGAN')
sys.path.append('/home/cwh/CV_project_2026/DragDiffusion')

def time_function(func, *args, **kwargs) -> Tuple[float, any]:
    """测量函数执行时间的辅助函数"""
    start_time = time.time()
    result = func(*args, **kwargs)
    end_time = time.time()
    return end_time - start_time, result

class SpeedTester:
    def __init__(self, draggan_path: str = '/home/cwh/CV_project_2026/DragGAN',
                 dragdiffusion_path: str = '/home/cwh/CV_project_2026/DragDiffusion'):
        self.draggan_path = draggan_path
        self.dragdiffusion_path = dragdiffusion_path
        self.results = {}

    def _generate_draggan_images(self, network_pkl: str, seeds: list, truncation_psi: float,
                                noise_mode: str, outdir: str):
        """直接使用StyleGAN生成图像的核心逻辑"""
        import torch
        import dnnlib
        import legacy
        from PIL import Image as PILImage

        print('Loading networks from "%s"...' % network_pkl)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        dtype = torch.float32

        with dnnlib.util.open_url(network_pkl) as f:
            G = legacy.load_network_pkl(f)['G_ema'].to(device, dtype=dtype)

        os.makedirs(outdir, exist_ok=True)

        # Labels.
        label = torch.zeros([1, G.c_dim], device=device)

        # Generate images.
        for seed_idx, seed in enumerate(seeds):
            print('Generating image for seed %d (%d/%d) ...' % (seed, seed_idx, len(seeds)))
            z = torch.from_numpy(np.random.RandomState(seed).randn(1, G.z_dim)).to(device, dtype=dtype)

            img = G(z, label, truncation_psi=truncation_psi, noise_mode=noise_mode)
            img = (img.permute(0, 2, 3, 1) * 127.5 + 128).clamp(0, 255).to(torch.uint8)
            PILImage.fromarray(img[0].cpu().numpy(), 'RGB').save(f'{outdir}/seed{seed:04d}.png')

    def test_draggan_generation(self, num_images: int = 10, seed_start: int = 0) -> Dict[str, float]:
        """测试DragGAN的图像生成速度"""
        print(f"\n=== 测试DragGAN生成速度 (生成{num_images}张图像) ===")

        try:
            import torch
            import dnnlib
            import legacy
            from PIL import Image as PILImage

            # 检查CUDA可用性
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            print(f"使用设备: {device}")

            # 下载或使用预训练模型
            network_pkl = "https://api.ngc.nvidia.com/v2/models/nvidia/research/stylegan3/versions/1/files/stylegan3-r-afhqv2-512x512.pkl"

            # 创建临时输出目录
            outdir = os.path.join(self.draggan_path, 'temp_speed_test')
            os.makedirs(outdir, exist_ok=True)

            # 生成种子列表
            seeds = list(range(seed_start, seed_start + num_images))

            print(f"开始生成{num_images}张图像...")

            # 测量生成时间 - 直接使用StyleGAN生成逻辑
            generation_time, _ = time_function(self._generate_draggan_images,
                network_pkl=network_pkl,
                seeds=seeds,
                truncation_psi=1.0,
                noise_mode='const',
                outdir=outdir
            )

            # 清理临时文件
            import shutil
            if os.path.exists(outdir):
                shutil.rmtree(outdir)

            results = {
                'total_time': generation_time,
                'avg_time_per_image': generation_time / num_images,
                'images_per_second': num_images / generation_time,
                'num_images': num_images,
                'resolution': '512x512',
                'model': 'StyleGAN3-AFHQv2'
            }

            print(".2f")
            print(".2f")
            print(".2f")
            return results

        except Exception as e:
            print(f"DragGAN测试失败: {str(e)}")
            return {'error': str(e)}

    def test_dragdiffusion_generation(self, num_images: int = 10, prompt: str = "a photo of a cat") -> Dict[str, float]:
        """测试DragDiffusion的图像生成速度"""
        print(f"\n=== 测试DragDiffusion生成速度 (生成{num_images}张图像) ===")

        try:
            import torch
            from drag_pipeline import DragPipeline
            from diffusers import DDIMScheduler

            # 检查CUDA可用性
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            print(f"使用设备: {device}")

            # 初始化pipeline
            print("初始化DragDiffusion pipeline...")
            pipe = DragPipeline.from_pretrained(
                "runwayml/stable-diffusion-v1-5",
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
            ).to(device)

            # 修改UNet前向传播
            pipe.modify_unet_forward()

            # 设置调度器
            pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
            pipe.scheduler.set_timesteps(50)  # 使用50步推理

            print(f"开始生成{num_images}张图像，提示词: '{prompt}'")

            generation_times = []

            for i in range(num_images):
                print(f"生成图像 {i+1}/{num_images}...")

                # 为每张图像使用不同的种子
                generator = torch.Generator(device=device).manual_seed(42 + i)

                # 测量单张图像生成时间
                gen_time, _ = time_function(
                    pipe,
                    prompt=prompt,
                    height=512,
                    width=512,
                    num_inference_steps=50,
                    guidance_scale=7.5,
                    generator=generator,
                    return_intermediates=False
                )

                generation_times.append(gen_time)
                print(".2f")
            total_time = sum(generation_times)
            avg_time = np.mean(generation_times)
            std_time = np.std(generation_times)

            results = {
                'total_time': total_time,
                'avg_time_per_image': avg_time,
                'std_time_per_image': std_time,
                'images_per_second': num_images / total_time,
                'num_images': num_images,
                'resolution': '512x512',
                'model': 'Stable-Diffusion-v1-5',
                'steps': 50,
                'guidance_scale': 7.5
            }

            print(".2f")
            print(".2f")
            print(".2f")
            print(".2f")
            return results

        except Exception as e:
            print(f"DragDiffusion测试失败: {str(e)}")
            import traceback
            traceback.print_exc()
            return {'error': str(e)}

    def run_comparison(self, num_images: int = 10) -> Dict[str, Dict]:
        """运行完整对比测试"""
        print("开始生成速度对比测试")
        print("=" * 50)

        # 测试DragGAN
        draggan_results = self.test_draggan_generation(num_images)

        # 测试DragDiffusion
        dragdiffusion_results = self.test_dragdiffusion_generation(num_images)

        # 保存结果
        self.results = {
            'draggan': draggan_results,
            'dragdiffusion': dragdiffusion_results
        }

        return self.results

    def check_conda_environment(self, env_name: str) -> bool:
        """检查conda环境是否存在"""
        try:
            result = subprocess.run(['conda', 'env', 'list'], capture_output=True, text=True)
            if result.returncode == 0:
                return env_name in result.stdout
            return False
        except Exception as e:
            print(f"检查conda环境失败: {str(e)}")
            return False

    def run_test_in_environment(self, env_name: str, test_type: str, num_images: int = 5, prompt: str = None) -> Dict:
        """在指定的conda环境中运行测试"""
        script_path = os.path.abspath(__file__)

        # 首先检查环境是否存在
        if not self.check_conda_environment(env_name):
            error_msg = f"Conda环境 '{env_name}' 不存在。请检查环境名称或使用 'conda env list' 查看可用环境。"
            print(f"错误: {error_msg}")
            return {'error': error_msg}

        # 构建直接使用环境Python的命令
        env_python = f"/home/cwh/miniconda3/envs/{env_name}/bin/python"

        if not os.path.exists(env_python):
            error_msg = f"环境Python路径不存在: {env_python}"
            print(f"错误: {error_msg}")
            return {'error': error_msg}

        cmd = [
            env_python, script_path,
            f'--{test_type}-only',
            '--num-images', str(num_images)
        ]

        if prompt and test_type == 'dragdiffusion':
            cmd.extend(['--prompt', prompt])

        print(f"在环境 '{env_name}' 中运行 {test_type} 测试...")
        print(f"执行命令: {' '.join(cmd)}")

        try:
            result = subprocess.run(cmd, capture_output=True, text=True, cwd=os.path.dirname(script_path))
            if result.returncode == 0:
                # 解析输出结果
                output_lines = result.stdout.strip().split('\n')
                results = {}
                for line in output_lines:
                    if '总时间:' in line:
                        results['total_time'] = float(line.split(':')[1].strip().split('秒')[0])
                    elif '平均每张:' in line:
                        results['avg_time_per_image'] = float(line.split(':')[1].strip().split('秒')[0])
                    elif '每秒生成:' in line:
                        results['images_per_second'] = float(line.split(':')[1].strip().split('张')[0])
                return results
            else:
                print(f"子进程执行失败:")
                print(f"STDOUT: {result.stdout}")
                print(f"STDERR: {result.stderr}")
                return {'error': f'子进程执行失败: {result.stderr}'}
        except Exception as e:
            print(f"运行子进程时出错: {str(e)}")
            return {'error': str(e)}

    def print_comparison_summary(self):
        """打印对比总结"""
        if not self.results:
            print("没有测试结果可显示")
            return

        print("\n" + "=" * 60)
        print("生成速度对比总结")
        print("=" * 60)

        draggan = self.results.get('draggan', {})
        dragdiffusion = self.results.get('dragdiffusion', {})

        if 'error' in draggan:
            print(f"DragGAN测试失败: {draggan['error']}")
        else:
            print("DragGAN (StyleGAN3):")
            print("2d")
            print("2d")
            print("2d")

        print()

        if 'error' in dragdiffusion:
            print(f"DragDiffusion测试失败: {dragdiffusion['error']}")
        else:
            print("DragDiffusion (Stable Diffusion):")
            print("2d")
            print("2d")
            print("2d")

        # 计算速度对比
        if 'error' not in draggan and 'error' not in dragdiffusion:
            draggan_speed = draggan.get('images_per_second', 0)
            dragdiffusion_speed = dragdiffusion.get('images_per_second', 0)

            if dragdiffusion_speed > 0:
                speedup_ratio = draggan_speed / dragdiffusion_speed
                if speedup_ratio > 1:
                    print(".2f")
                else:
                    print(".2f")
def main():
    parser = argparse.ArgumentParser(description='对比DragGAN和DragDiffusion的生成速度')
    parser.add_argument('--num-images', type=int, default=5,
                       help='每种方法生成的图像数量')
    parser.add_argument('--draggan-path', type=str,
                       default='/home/cwh/CV_project_2026/DragGAN',
                       help='DragGAN项目路径')
    parser.add_argument('--dragdiffusion-path', type=str,
                       default='/home/cwh/CV_project_2026/DragDiffusion',
                       help='DragDiffusion项目路径')
    parser.add_argument('--draggan-env', type=str,
                       default='stylegan3',
                       help='DragGAN使用的conda环境名称')
    parser.add_argument('--dragdiffusion-env', type=str,
                       default='dragdiff',
                       help='DragDiffusion使用的conda环境名称')
    parser.add_argument('--prompt', type=str,
                       default='a realistic photo of a cat on a couch',
                       help='用于DragDiffusion的提示词')
    parser.add_argument('--use-subprocess', action='store_true',
                       help='是否使用子进程在不同环境中运行测试（需要conda）')
    parser.add_argument('--draggan-only', action='store_true',
                       help='仅运行DragGAN测试（用于子进程模式）')
    parser.add_argument('--dragdiffusion-only', action='store_true',
                       help='仅运行DragDiffusion测试（用于子进程模式）')

    args = parser.parse_args()

    # 检查是否是单独运行某个测试
    if hasattr(args, 'draggan_only') and args.draggan_only:
        tester = SpeedTester(args.draggan_path, args.dragdiffusion_path)
        results = tester.test_draggan_generation(args.num_images)
        print(f"总时间: {results.get('total_time', 'N/A')}秒")
        print(f"平均每张: {results.get('avg_time_per_image', 'N/A')}秒")
        print(f"每秒生成: {results.get('images_per_second', 'N/A')}张")
        return

    if hasattr(args, 'dragdiffusion_only') and args.dragdiffusion_only:
        tester = SpeedTester(args.draggan_path, args.dragdiffusion_path)
        results = tester.test_dragdiffusion_generation(args.num_images, args.prompt)
        print(f"总时间: {results.get('total_time', 'N/A')}秒")
        print(f"平均每张: {results.get('avg_time_per_image', 'N/A')}秒")
        print(f"每秒生成: {results.get('images_per_second', 'N/A')}张")
        return

    # 创建测试器
    tester = SpeedTester(args.draggan_path, args.dragdiffusion_path)

    # 检查当前环境
    current_env = os.environ.get('CONDA_DEFAULT_ENV', 'base')
    print(f"当前conda环境: {current_env}")

    if args.use_subprocess:
        print("使用子进程模式在不同环境中运行测试...")

        # 在不同环境中运行测试
        draggan_results = tester.run_test_in_environment(
            args.draggan_env, 'draggan', args.num_images
        )
        dragdiffusion_results = tester.run_test_in_environment(
            args.dragdiffusion_env, 'dragdiffusion', args.num_images, args.prompt
        )

        results = {
            'draggan': draggan_results,
            'dragdiffusion': dragdiffusion_results
        }
    else:
        print(f"注意: 请确保在正确的环境中运行测试!")
        print(f"  - DragGAN 应该在 '{args.draggan_env}' 环境中运行")
        print(f"  - DragDiffusion 应该在 '{args.dragdiffusion_env}' 环境中运行")
        print(f"  - 当前环境: {current_env}")
        print("")

        # 运行对比测试
        results = tester.run_comparison(args.num_images)

    # 打印总结
    if not args.use_subprocess:
        tester.results = results
        tester.print_comparison_summary()
    else:
        # 手动打印总结
        print("\n" + "=" * 60)
        print("生成速度对比总结")
        print("=" * 60)

        draggan = results.get('draggan', {})
        dragdiffusion = results.get('dragdiffusion', {})

        if 'error' in draggan:
            print(f"DragGAN测试失败: {draggan['error']}")
        else:
            print("DragGAN (StyleGAN3):")
            print("2d")
            print("2d")
            print("2d")

        print()

        if 'error' in dragdiffusion:
            print(f"DragDiffusion测试失败: {dragdiffusion['error']}")
        else:
            print("DragDiffusion (Stable Diffusion):")
            print("2d")
            print("2d")
            print("2d")

        # 计算速度对比
        if 'error' not in draggan and 'error' not in dragdiffusion:
            draggan_speed = draggan.get('images_per_second', 0)
            dragdiffusion_speed = dragdiffusion.get('images_per_second', 0)

            if dragdiffusion_speed > 0:
                speedup_ratio = draggan_speed / dragdiffusion_speed
                if speedup_ratio > 1:
                    print(".2f")
                else:
                    print(".2f")

    print("\n测试完成!")

if __name__ == '__main__':
    main()