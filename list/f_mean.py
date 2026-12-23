import pandas as pd
import numpy as np
import os
from tqdm import tqdm

# 1. Load the CSV file
csv_path = 'list/MSAD/MSAD_I3D_WS_Test.csv'  # Set the CSV filename
df = pd.read_csv(csv_path)

lengths = []

print("正在根据 CSV 路径读取特征长度...")

# 2. Iterate over the path column
for path in tqdm(df['path']):
    if os.path.exists(path):
        try:
            # Use mmap_mode='r' to inspect the header without loading the array into memory
            data = np.load(path, mmap_mode='r')
            # Expect feature shape (T, D), e.g., (T, 2048)
            lengths.append(data.shape[0])
        except Exception as e:
            print(f"读取失败: {path}, 错误: {e}")
    else:
        print(f"文件不存在: {path}")

# 3. Compute and report summary statistics
if lengths:
    avg_len = sum(lengths) / len(lengths)
    print("\n统计结果：")
    print(f"处理文件总数: {len(lengths)}")
    print(f"平均长度 (T): {avg_len:.2f}")
    print(f"最大长度: {max(lengths)}")
    print(f"最小长度: {min(lengths)}")
    print(f"所有特征 T 的总和: {sum(lengths)}")
    
    # For AUC evaluation, this sum times 16 should match the ground-truth length
    print(f"预计对应的总帧数 (T * 16): {sum(lengths) * 16}")
else:
    print("未获取到任何有效的特征长度。")