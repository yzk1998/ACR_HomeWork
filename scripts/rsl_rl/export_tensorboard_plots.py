#!/usr/bin/env python3
"""
将TensorBoard日志导出为曲线图片
用法: python export_tensorboard_plots.py [--logdir LOG_DIR] [--outdir OUTPUT_DIR] [--run RUN_NAME]
"""

import argparse
import os
from pathlib import Path
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def load_tensorboard_logs(log_dir: str) -> dict:
    """
    加载TensorBoard日志文件
    
    Args:
        log_dir: 包含TensorBoard事件文件的目录
        
    Returns:
        包含所有标量数据的字典 {tag: {'steps': [], 'values': []}}
    """
    event_acc = EventAccumulator(log_dir)
    event_acc.Reload()
    
    # 获取所有标量标签
    scalar_tags = event_acc.Tags().get('scalars', [])
    
    data = {}
    for tag in scalar_tags:
        events = event_acc.Scalars(tag)
        steps = [e.step for e in events]
        values = [e.value for e in events]
        data[tag] = {'steps': steps, 'values': values}
    
    return data


def plot_scalar(steps: list, values: list, tag: str, output_path: str):
    """
    绘制单个标量曲线
    
    Args:
        steps: 训练步数列表
        values: 对应的值列表
        tag: 标量标签名
        output_path: 输出图片路径
    """
    plt.figure(figsize=(10, 6))
    plt.plot(steps, values, linewidth=1.5)
    plt.xlabel('Steps', fontsize=12)
    plt.ylabel('Value', fontsize=12)
    plt.title(tag, fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_grouped_scalars(data: dict, group_name: str, output_path: str):
    """
    将相关的多个标量绘制在同一张图上
    
    Args:
        data: 标量数据字典
        group_name: 组名
        output_path: 输出图片路径
    """
    plt.figure(figsize=(12, 8))
    
    for tag, values in data.items():
        # 使用标签的最后部分作为图例名
        label = tag.split('/')[-1]
        plt.plot(values['steps'], values['values'], linewidth=1.5, label=label)
    
    plt.xlabel('Steps', fontsize=12)
    plt.ylabel('Value', fontsize=12)
    plt.title(group_name, fontsize=14)
    plt.legend(loc='best', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def group_tags_by_prefix(tags: list) -> dict:
    """
    根据前缀对标签进行分组
    
    Args:
        tags: 标签列表
        
    Returns:
        分组后的字典 {prefix: [tags]}
    """
    groups = defaultdict(list)
    for tag in tags:
        if '/' in tag:
            prefix = tag.rsplit('/', 1)[0]
        else:
            prefix = 'misc'
        groups[prefix].append(tag)
    return groups


def export_plots(log_dir: str, output_dir: str, plot_individual: bool = True, plot_grouped: bool = True):
    """
    导出TensorBoard曲线图
    
    Args:
        log_dir: TensorBoard日志目录
        output_dir: 输出目录
        plot_individual: 是否绘制单独的图
        plot_grouped: 是否绘制分组的图
    """
    print(f"加载日志: {log_dir}")
    data = load_tensorboard_logs(log_dir)
    
    if not data:
        print("未找到任何标量数据!")
        return
    
    print(f"找到 {len(data)} 个标量指标")
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 绘制单独的图
    if plot_individual:
        individual_dir = os.path.join(output_dir, 'individual')
        os.makedirs(individual_dir, exist_ok=True)
        
        for tag, values in data.items():
            # 将标签名转换为有效的文件名
            safe_name = tag.replace('/', '_').replace('\\', '_').replace(':', '_')
            output_path = os.path.join(individual_dir, f"{safe_name}.png")
            plot_scalar(values['steps'], values['values'], tag, output_path)
            print(f"  已保存: {output_path}")
    
    # 绘制分组的图
    if plot_grouped:
        grouped_dir = os.path.join(output_dir, 'grouped')
        os.makedirs(grouped_dir, exist_ok=True)
        
        groups = group_tags_by_prefix(list(data.keys()))
        
        for group_name, tags in groups.items():
            if len(tags) > 1:
                group_data = {tag: data[tag] for tag in tags}
                safe_name = group_name.replace('/', '_').replace('\\', '_').replace(':', '_')
                output_path = os.path.join(grouped_dir, f"{safe_name}.png")
                plot_grouped_scalars(group_data, group_name, output_path)
                print(f"  已保存分组图: {output_path}")
    
    print(f"\n所有图片已导出到: {output_dir}")


def find_latest_run(base_dir: str) -> str:
    """
    找到最新的运行目录
    
    Args:
        base_dir: 基础目录
        
    Returns:
        最新运行目录的路径
    """
    runs = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]
    if not runs:
        raise ValueError(f"在 {base_dir} 中未找到任何运行目录")
    
    # 按名称排序（假设目录名包含日期时间）
    runs.sort(reverse=True)
    return os.path.join(base_dir, runs[0])


def main():
    parser = argparse.ArgumentParser(description='将TensorBoard日志导出为曲线图片')
    parser.add_argument('--logdir', type=str, 
                        default='logs/rsl_rl/pf_tron_1a_flat',
                        help='TensorBoard日志目录 (默认: logs/rsl_rl/pf_tron_1a_flat)')
    parser.add_argument('--outdir', type=str, 
                        default=None,
                        help='输出目录 (默认: 在logdir下创建plots文件夹)')
    parser.add_argument('--run', type=str, 
                        default=None,
                        help='指定运行名称，如 "2026-01-05_21-17-47"。默认使用最新的运行')
    parser.add_argument('--all-runs', action='store_true',
                        help='导出所有运行的图片')
    parser.add_argument('--no-individual', action='store_true',
                        help='不生成单独的图片')
    parser.add_argument('--no-grouped', action='store_true',
                        help='不生成分组的图片')
    
    args = parser.parse_args()
    
    # 获取脚本所在目录的父目录作为项目根目录
    script_dir = Path(__file__).parent
    project_root = script_dir.parent.parent
    
    # 处理相对路径
    if not os.path.isabs(args.logdir):
        base_dir = project_root / args.logdir
    else:
        base_dir = Path(args.logdir)
    
    if not base_dir.exists():
        print(f"错误: 日志目录不存在: {base_dir}")
        return
    
    if args.all_runs:
        # 导出所有运行
        runs = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]
        runs.sort()
        
        for run in runs:
            log_dir = base_dir / run
            output_dir = args.outdir if args.outdir else str(log_dir / 'plots')
            if not os.path.isabs(output_dir):
                output_dir = str(project_root / output_dir)
            
            print(f"\n{'='*60}")
            print(f"处理运行: {run}")
            print(f"{'='*60}")
            
            try:
                export_plots(
                    str(log_dir),
                    output_dir if args.outdir else str(log_dir / 'plots'),
                    plot_individual=not args.no_individual,
                    plot_grouped=not args.no_grouped
                )
            except Exception as e:
                print(f"处理 {run} 时出错: {e}")
    else:
        # 导出单个运行
        if args.run:
            log_dir = base_dir / args.run
            if not log_dir.exists():
                print(f"错误: 指定的运行不存在: {log_dir}")
                return
        else:
            log_dir = Path(find_latest_run(str(base_dir)))
            print(f"使用最新运行: {log_dir.name}")
        
        output_dir = args.outdir if args.outdir else str(log_dir / 'plots')
        if args.outdir and not os.path.isabs(output_dir):
            output_dir = str(project_root / output_dir)
        
        export_plots(
            str(log_dir),
            output_dir,
            plot_individual=not args.no_individual,
            plot_grouped=not args.no_grouped
        )


if __name__ == '__main__':
    main()
