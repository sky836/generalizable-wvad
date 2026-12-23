import pandas as pd
import re

# 1. Load the CLIP CSV
# Expect path and label columns, e.g., in clip_train.csv
old_csv = 'list/XD/xd_CLIP_rgbtest.csv' 
df = pd.read_csv(old_csv, names=['path', 'label'])

def convert_path_only(path):
    # Step A: Replace the root directory
    # Replace XDTrainClipFeatures with I3DTrain
    new_path = path.replace('XDTrainClipFeatures', 'I3DTrain')
    
    # Step B: Remove CLIP augmentation suffixes (__0 through __9)
    # Replace the trailing __<index>.npy with .npy
    # All crop variants map to the same .npy file
    new_path = re.sub(r'__\d\.npy$', '.npy', new_path)
    
    return new_path

# 2. Convert only the path column
df['path'] = df['path'].apply(convert_path_only)

# 3. Preserve the original labels, e.g., B2-0-0

# 4. Remove duplicate entries
# All ten CLIP crops now point to the same I3D file
# Keep each video only once in the training list
df_clean = df.drop_duplicates(subset=['path'])

# 5. Save the results
output_file = 'i3d_test_list.csv'
df_clean.to_csv(output_file, index=False, header=False)

print(f"转换完成！")
print(f"原始记录数: {len(df)}")
print(f"去重后记录数（对应 I3D 文件数）: {len(df_clean)}")