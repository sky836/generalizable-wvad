import numpy as np
import pandas as pd
import os
from tqdm import tqdm

# 1. Read the original CSV
input_csv = 'list/MSAD/MSAD_I3D_WS_Train.csv' # Set the input filename
df = pd.read_csv(input_csv)

new_data = []

# Keep the split features in a separate directory
save_dir = '/home/ma-user/work/datasets/MSAD/MSAD_I3D_WS_10/train'
os.makedirs(save_dir, exist_ok=True)

for index, row in tqdm(df.iterrows(), total=df.shape[0]):
    path = row['path']
    label = row['label']
    
    # Check that the file exists
    if not os.path.exists(path):
        continue
        
    # Load features of shape (T, 10, D)
    feature = np.load(path)
    
    # Get the file stem, e.g., Assault_1_i3d
    base_name = os.path.basename(path).replace('.npy', '')
    
    # Iterate over the ten crops
    for i in range(10):
        # Extract crop i with shape (T, D)
        crop_feature = feature[:, i, :]
        
        # Build the output filename and path
        new_filename = f"{base_name}_{i}.npy"
        new_path = os.path.join(save_dir, new_filename)
        
        # Save the extracted features
        np.save(new_path, crop_feature)
        
        # Append the entry to the output list
        new_data.append({'path': new_path, 'label': label})

# 2. Write the new CSV
new_df = pd.DataFrame(new_data)
new_df.to_csv('MSAD_I3D_WS_Train.csv', index=False)
print(f"处理完成，新生成了 {len(new_data)} 个文件。")