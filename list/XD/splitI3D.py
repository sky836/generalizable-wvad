import pandas as pd
import numpy as np
import os
from tqdm import tqdm

# 1. 配置路径
input_csv = 'list/XD/i3d_test_list.csv'  # 你之前的 I3D CSV 文件
output_csv = 'i3d_test_list_split.csv'
# 建议新建一个目录存放拆分后的特征，避免弄乱原始特征
output_dir_base = '/home/ma-user/work/datasets/XD_Violence/I3DTest'

if not os.path.exists(output_dir_base):
    os.makedirs(output_dir_base)

# 2. 读取原始数据
df = pd.read_csv(input_csv, names=['path', 'label'])
new_records = []

print("正在处理并拆分特征文件...")
for _, row in tqdm(df.iterrows(), total=len(df)):
    old_path = row['path']
    label = row['label']
    
    if not os.path.exists(old_path):
        print(f"跳过不存在的文件: {old_path}")
        continue
    
    try:
        # 3. 加载特征 (T, 5, 1024)
        feature = np.load(old_path)
        
        # 确认维度是否符合预期
        if len(feature.shape) == 3 and feature.shape[1] == 5:
            # 获取基础文件名 (不含路径和后缀)
            base_name = os.path.splitext(os.path.basename(old_path))[0]
            
            # 4. 拆分 5 次增强
            for i in range(5):
                sub_feature = feature[:, i, :] # 提取出 (T, 1024)
                
                # 定义新文件名和新路径
                new_file_name = f"{base_name}_{i}.npy"
                new_file_path = os.path.join(output_dir_base, new_file_name)
                
                # 保存拆分后的特征
                np.save(new_file_path, sub_feature)
                
                # 记录到新列表
                new_records.append([new_file_path, label])
        else:
            print(f"文件维度不匹配 {feature.shape}: {old_path}")
            
    except Exception as e:
        print(f"处理文件 {old_path} 出错: {e}")

# 5. 生成新的 CSV 文件
new_df = pd.DataFrame(new_records, columns=['path', 'label'])
new_df.to_csv(output_csv, index=False, header=False)

print(f"处理完成！")
print(f"新 CSV 已保存至: {output_csv}")
print(f"总记录数从 {len(df)} 增加到 {len(new_df)}")