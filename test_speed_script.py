#!/usr/bin/env python3
"""
测试速度对比脚本的功能
"""

import os
import sys
import subprocess

def test_basic_functionality():
    """测试脚本的基本功能"""
    print("测试脚本基本功能...")

    # 测试帮助信息
    result = subprocess.run([sys.executable, 'speed_comparison.py', '--help'],
                          capture_output=True, text=True, cwd='/home/cwh/CV_project_2026')
    assert result.returncode == 0, "帮助信息显示失败"
    assert '--use-subprocess' in result.stdout, "缺少子进程参数"
    assert '--draggan-env' in result.stdout, "缺少环境参数"
    print("✓ 帮助信息测试通过")

    # 测试语法检查
    result = subprocess.run([sys.executable, '-m', 'py_compile', 'speed_comparison.py'],
                          capture_output=True, cwd='/home/cwh/CV_project_2026')
    assert result.returncode == 0, f"语法检查失败: {result.stderr}"
    print("✓ 语法检查通过")

    print("所有基本功能测试通过!")

if __name__ == '__main__':
    test_basic_functionality()