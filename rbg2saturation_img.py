#!/usr/bin/env python3
import cv2
import os
import argparse
from pathlib import Path


def extract_s_channel(input_path, output_path):
    """提取HSV的S通道并保存为8位单通道"""
    img = cv2.imread(str(input_path))
    if img is None:
        print(f"✗ 无法读取: {input_path}")
        return False

    # 转HSV，提取S通道(索引1)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    s_channel = hsv[:, :, 1]

    # 保存8位单通道
    cv2.imwrite(str(output_path), s_channel)
    print(f"✓ {input_path.name} (S: {s_channel.min()}-{s_channel.max()})")
    return True


def batch_process(input_dir, output_dir, recursive=False):
    """批量处理文件夹"""
    input_path = Path(input_dir)
    output_path = Path(output_dir)

    # 支持的图片格式
    extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp'}

    # 收集所有图片
    if recursive:
        files = [f for f in input_path.rglob('*') if f.suffix.lower() in extensions]
    else:
        files = [f for f in input_path.iterdir()
                 if f.is_file() and f.suffix.lower() in extensions]

    if not files:
        print(f"未找到图片: {input_dir}")
        return

    # 创建输出目录
    output_path.mkdir(parents=True, exist_ok=True)

    print(f"找到 {len(files)} 个文件，开始处理...\\n")

    success = 0
    for file in files:
        if recursive:
            # 保持子目录结构，文件名不变
            rel_path = file.relative_to(input_path)
            out_file = output_path / rel_path
            out_file.parent.mkdir(parents=True, exist_ok=True)
        else:
            # 直接保存到输出目录，文件名不变
            out_file = output_path / file.name

        if extract_s_channel(file, out_file):
            success += 1

    print(f"\\n完成: {success}/{len(files)} → {output_path.absolute()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='提取S通道，文件名保持不变')
    parser.add_argument('--input', required=True, help='输入文件夹路径')
    parser.add_argument('--output', required=True, help='输出文件夹路径')
    parser.add_argument('-r', '--recursive', action='store_true',
                        help='递归处理子文件夹')
    args = parser.parse_args()

    batch_process(args.input, args.output, args.recursive)