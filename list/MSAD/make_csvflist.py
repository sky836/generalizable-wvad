import pandas as pd
import os

# 1. 读取 txt 文件中的路径
with open('list/MSAD/MSAD_I3D_WS_Train.list', 'r') as f:
    paths = [line.strip() for line in f if line.strip()]

data = []

for path in paths:
    # 获取文件名（如：Water_incident_3_i3d.npy）
    filename = os.path.basename(path)
    
    # 2. 标签逻辑判断
    if 'normal' in filename.lower():
        label = 'Normal'
    else:
        # 假设类别名在第一个下划线之前，例如 "Water_incident" 或 "Water"
        # 根据你的例子，这里提取 "Water_incident"
        # 如果逻辑更复杂，可以根据实际文件名结构调整 split 参数
        label = filename.split('_i3d')[0].rsplit('_', 1)[0] 
        # 上面的逻辑会把 "Water_incident_3" 变成 "Water_incident"

    data.append({'path': path, 'label': label})

# 3. 生成 DataFrame 并保存
df = pd.DataFrame(data)
df.to_csv('MSAD_I3D_WS_Train.csv', index=False)

print("CSV 文件已生成，前几行如下：")
print(df.head())