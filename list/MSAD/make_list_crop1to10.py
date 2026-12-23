import pandas as pd

# 1. Read the original CSV file
df = pd.read_csv('list/MSAD/MSAD_CLIP_WS_Test.csv')

# 2. Define how to expand each entry
def expand_rows(row):
    new_rows = []
    original_path = row['path']
    label = row['label']
    
    # Change the directory from crop1 to crop10
    base_path = original_path.replace('/CLIP_features_pool_crop1/', '/CLIP_features_pool_crop10/')
    
    # Remove .npy before appending crop indices
    path_without_ext = base_path.rsplit('.npy', 1)[0]
    
    # Generate paths for crops 0 through 9
    for i in range(10):
        new_path = f"{path_without_ext}_{i}.npy"
        new_rows.append({'path': new_path, 'label': label})
    
    return new_rows

# 3. Expand each row into crop entries
expanded_data = []
for _, row in df.iterrows():
    expanded_data.extend(expand_rows(row))

# 4. Build a new DataFrame
new_df = pd.DataFrame(expanded_data)

# 5. Save to a new CSV
new_df.to_csv('list/MSAD/MSAD_CLIP_WS_Test_Crop10.csv', index=False)

print(f"处理完成！原始行数: {len(df)}, 扩展后行数: {len(new_df)}")