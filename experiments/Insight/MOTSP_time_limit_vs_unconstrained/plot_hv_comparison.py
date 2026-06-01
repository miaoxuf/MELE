#!/usr/bin/env python3
"""
HV值比较曲线图绘制脚本
比较algorithm1和algorithm2随迭代的HV值演化
"""

import pandas as pd
import matplotlib.pyplot as plt
import os

def load_algorithm_results(algorithm_folder: str) -> pd.DataFrame:
    """
    加载算法的HV结果数据

    Args:
        algorithm_folder: 算法文件夹路径

    Returns:
        包含HV结果的DataFrame
    """
    hv_file = os.path.join(algorithm_folder, 'hv_average.csv')

    if not os.path.exists(hv_file):
        raise FileNotFoundError(f"找不到文件: {hv_file}")

    df = pd.read_csv(hv_file)
    print(f"成功加载数据: {hv_file}")
    print(f"数据形状: {df.shape}, 列: {list(df.columns)}")

    return df

def plot_hv_comparison(algo1_df: pd.DataFrame, algo2_df: pd.DataFrame,
                       algo1_name: str, algo2_name: str,
                       output_path: str):
    """
    绘制两个算法的HV值比较图

    Args:
        algo1_df: 算法1的数据
        algo2_df: 算法2的数据
        algo1_name: 算法1的名称
        algo2_name: 算法2的名称
        output_path: 输出图像路径
    """
    plt.figure(figsize=(14, 7))

    # 算法1曲线
    if not algo1_df.empty:
        generations1 = algo1_df['Generation'].values
        avg_values1 = algo1_df['Avg_HV'].values
        std_values1 = algo1_df['Std_HV'].values

        plt.plot(generations1, avg_values1, marker='o', linewidth=2,
                markersize=3, label=algo1_name, color='#1f77b4')
        plt.fill_between(generations1,
                        avg_values1 - std_values1,
                        avg_values1 + std_values1,
                        alpha=0.2, color='#1f77b4')

    # 算法2曲线
    if not algo2_df.empty:
        generations2 = algo2_df['Generation'].values
        avg_values2 = algo2_df['Avg_HV'].values
        std_values2 = algo2_df['Std_HV'].values

        plt.plot(generations2, avg_values2, marker='s', linewidth=2,
                markersize=3, label=algo2_name, color='#ff7f0e')
        plt.fill_between(generations2,
                        avg_values2 - std_values2,
                        avg_values2 + std_values2,
                        alpha=0.2, color='#ff7f0e')

    plt.xticks(fontsize=16)
    plt.yticks(fontsize=16)
    plt.xlabel('Generation', fontsize=18)
    plt.ylabel('HV', fontsize=18)
    # plt.title('Algorithm Comparison on MOTSP: HV Evolution', fontsize=16, fontweight='bold')
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.legend(fontsize=18, loc='lower right', framealpha=0.9)
    plt.tight_layout()

    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"比较图已保存至: {output_path}")

def main():
    """主函数"""
    # 算法文件夹路径
    algo1_folder = "algorithm1--Keep time complexity not exceeding O(n log n)"
    algo2_folder = "algorithm2--Keep time complexity reasonable"

    # 算法名称（用于图例）
    algo1_name = "Algorithm 1 (O(n log n))"
    algo2_name = "Algorithm 2 (Reasonable Complexity)"

    # 输出图像路径
    output_path = "algorithm_hv_comparison.png"

    print("=" * 60)
    print("HV值比较曲线图生成")
    print("=" * 60)

    # 加载数据
    print("\n正在加载数据...")
    algo1_df = load_algorithm_results(algo1_folder)
    algo2_df = load_algorithm_results(algo2_folder)

    # 绘制比较图
    print("\n正在绘制比较图...")
    plot_hv_comparison(algo1_df, algo2_df, algo1_name, algo2_name, output_path)

    print("\n" + "=" * 60)
    print("完成!")
    print("=" * 60)

if __name__ == "__main__":
    main()
