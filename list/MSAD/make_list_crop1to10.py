import pandas as pd

# 1. 读取原始 CSV 文件
df = pd.read_csv('list/MSAD/MSAD_CLIP_WS_Test.csv')

# 2. 定义扩展逻辑
def expand_rows(row):
    new_rows = []
    original_path = row['path']
    label = row['label']
    
    # 替换文件夹名称从 crop1 到 crop10
    base_path = original_path.replace('/CLIP_features_pool_crop1/', '/CLIP_features_pool_crop10/')
    
    # 去掉原有的 .npy 后缀，以便添加 _0, _1 等
    path_without_ext = base_path.rsplit('.npy', 1)[0]
    
    # 循环生成 0-9 的新路径
    for i in range(10):
        new_path = f"{path_without_ext}_{i}.npy"
        new_rows.append({'path': new_path, 'label': label})
    
    return new_rows

# 3. 应用扩展逻辑并展开数据
expanded_data = []
for _, row in df.iterrows():
    expanded_data.extend(expand_rows(row))

# 4. 转换为新的 DataFrame
new_df = pd.DataFrame(expanded_data)

# 5. 保存为新的 CSV
new_df.to_csv('list/MSAD/MSAD_CLIP_WS_Test_Crop10.csv', index=False)

print(f"处理完成！原始行数: {len(df)}, 扩展后行数: {len(new_df)}")