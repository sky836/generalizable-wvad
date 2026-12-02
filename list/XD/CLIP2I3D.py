import pandas as pd
import re

# 1. 加载 CLIP 的 CSV 文件
# 假设原始文件名为 clip_train.csv，两列分别是 [路径, 标签]
old_csv = 'list/XD/xd_CLIP_rgbtest.csv' 
df = pd.read_csv(old_csv, names=['path', 'label'])

def convert_path_only(path):
    # 步骤 A: 替换根目录
    # 将 XDTrainClipFeatures 替换为 I3DTrain
    new_path = path.replace('XDTrainClipFeatures', 'I3DTrain')
    
    # 步骤 B: 去掉 CLIP 特有的数据增强后缀 (__0 到 __9)
    # 正则匹配文件名末尾的 "__数字.npy" 并统一替换为 ".npy"
    # 这样 A...__0.npy 和 A...__9.npy 都会变成 A... .npy
    new_path = re.sub(r'__\d\.npy$', '.npy', new_path)
    
    return new_path

# 2. 仅转换路径列
df['path'] = df['path'].apply(convert_path_only)

# 3. Label 列保持不动（保留你提到的 B2-0-0 等原始格式）

# 4. 执行去重
# 因为 CLIP 的 10 个增强文件现在都对应同一个 I3D 文件路径
# 我们必须去重，否则训练列表中同一个视频会出现 10 次
df_clean = df.drop_duplicates(subset=['path'])

# 5. 保存结果
output_file = 'i3d_test_list.csv'
df_clean.to_csv(output_file, index=False, header=False)

print(f"转换完成！")
print(f"原始记录数: {len(df)}")
print(f"去重后记录数（对应 I3D 文件数）: {len(df_clean)}")