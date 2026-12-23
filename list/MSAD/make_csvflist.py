import pandas as pd
import os

# 1. Read paths from the text file
with open('list/MSAD/MSAD_I3D_WS_Train.list', 'r') as f:
    paths = [line.strip() for line in f if line.strip()]

data = []

for path in paths:
    # Extract the filename, e.g., Water_incident_3_i3d.npy
    filename = os.path.basename(path)
    
    # 2. Determine the label
    if 'normal' in filename.lower():
        label = 'Normal'
    else:
        # Class names can contain underscores, as in Water_incident
        # Extract the class name Water_incident
        # Adjust the split if the filename format changes
        label = filename.split('_i3d')[0].rsplit('_', 1)[0] 
        # For example, Water_incident_3 becomes Water_incident

    data.append({'path': path, 'label': label})

# 3. Build and save the DataFrame
df = pd.DataFrame(data)
df.to_csv('MSAD_I3D_WS_Train.csv', index=False)

print("CSV 文件已生成，前几行如下：")
print(df.head())