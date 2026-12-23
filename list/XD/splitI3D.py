import pandas as pd
import numpy as np
import os
from tqdm import tqdm

# 1. Configure paths
input_csv = 'list/XD/i3d_test_list.csv'  # Original I3D CSV
output_csv = 'i3d_test_list_split.csv'
# Store split features separately from the originals
output_dir_base = '/home/ma-user/work/datasets/XD_Violence/I3DTest'

if not os.path.exists(output_dir_base):
    os.makedirs(output_dir_base)

# 2. Read the source data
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
        # 3. Load features of shape (T, 5, 1024)
        feature = np.load(old_path)
        
        # Check the expected shape
        if len(feature.shape) == 3 and feature.shape[1] == 5:
            # Get the filename without the directory or extension
            base_name = os.path.splitext(os.path.basename(old_path))[0]
            
            # 4. Separate the five augmented views
            for i in range(5):
                sub_feature = feature[:, i, :] # Extract a (T, 1024) array
                
                # Build the output filename and path
                new_file_name = f"{base_name}_{i}.npy"
                new_file_path = os.path.join(output_dir_base, new_file_name)
                
                # Save the split features
                np.save(new_file_path, sub_feature)
                
                # Append to the output list
                new_records.append([new_file_path, label])
        else:
            print(f"文件维度不匹配 {feature.shape}: {old_path}")
            
    except Exception as e:
        print(f"处理文件 {old_path} 出错: {e}")

# 5. Write the new CSV file
new_df = pd.DataFrame(new_records, columns=['path', 'label'])
new_df.to_csv(output_csv, index=False, header=False)

print(f"处理完成！")
print(f"新 CSV 已保存至: {output_csv}")
print(f"总记录数从 {len(df)} 增加到 {len(new_df)}")