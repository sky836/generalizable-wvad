import pandas as pd
import numpy as np
import os
from tqdm import tqdm

# 1. 加载 CSV 文件
csv_path = 'list/MSAD/MSAD_I3D_WS_Test.csv'  # 请替换为你实际的 CSV 文件名
df = pd.read_csv(csv_path)

lengths = []

print("正在根据 CSV 路径读取特征长度...")

# 2. 遍历 path 列
for path in tqdm(df['path']):
    if os.path.exists(path):
        try:
            # 使用 mmap_mode='r' 只读取文件头，不加载数据，速度极快
            data = np.load(path, mmap_mode='r')
            # 假设特征维度是 (T, D) 或 (T, 2048)
            lengths.append(data.shape[0])
        except Exception as e:
            print(f"读取失败: {path}, 错误: {e}")
    else:
        print(f"文件不存在: {path}")

# 3. 计算并输出统计结果
if lengths:
    avg_len = sum(lengths) / len(lengths)
    print("\n统计结果：")
    print(f"处理文件总数: {len(lengths)}")
    print(f"平均长度 (T): {avg_len:.2f}")
    print(f"最大长度: {max(lengths)}")
    print(f"最小长度: {min(lengths)}")
    print(f"所有特征 T 的总和: {sum(lengths)}")
    
    # 如果你之后需要计算 AUC，这个总和 * 16 应该等于你的 GT 长度
    print(f"预计对应的总帧数 (T * 16): {sum(lengths) * 16}")
else:
    print("未获取到任何有效的特征长度。")