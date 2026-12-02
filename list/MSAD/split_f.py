import numpy as np
import pandas as pd
import os
from tqdm import tqdm

# 1. 读取原始 CSV
input_csv = 'list/MSAD/MSAD_I3D_WS_Train.csv' # 换成你的文件名
df = pd.read_csv(input_csv)

new_data = []

# 创建存储拆分后特征的目录（建议不要和原文件混在一起）
save_dir = '/home/ma-user/work/datasets/MSAD/MSAD_I3D_WS_10/train'
os.makedirs(save_dir, exist_ok=True)

for index, row in tqdm(df.iterrows(), total=df.shape[0]):
    path = row['path']
    label = row['label']
    
    # 检查文件是否存在
    if not os.path.exists(path):
        continue
        
    # 加载特征 (T, 10, D)
    feature = np.load(path)
    
    # 获取基础文件名，例如 Assault_1_i3d
    base_name = os.path.basename(path).replace('.npy', '')
    
    # 遍历 10 个 crop
    for i in range(10):
        # 提取第 i 个 crop: 维度变为 (T, D)
        crop_feature = feature[:, i, :]
        
        # 构造新文件名和路径
        new_filename = f"{base_name}_{i}.npy"
        new_path = os.path.join(save_dir, new_filename)
        
        # 保存新特征
        np.save(new_path, crop_feature)
        
        # 记录到新的数据列表中
        new_data.append({'path': new_path, 'label': label})

# 2. 生成新的 CSV
new_df = pd.DataFrame(new_data)
new_df.to_csv('MSAD_I3D_WS_Train.csv', index=False)
print(f"处理完成，新生成了 {len(new_data)} 个文件。")