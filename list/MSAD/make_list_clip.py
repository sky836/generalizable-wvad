import pandas as pd
import os
import re

def generate_new_csv(old_csv_path, new_csv_path, root_dir):
    # 1. Recursively map file stems to full paths
    print("正在建立磁盘文件索引...")
    path_mapping = {}
    for root, dirs, files in os.walk(root_dir):
        for file in files:
            if file.endswith('.npy'):
                # Strip _clip.npy from the filename
                # Example: perdestrian_street1_clip.npy -> perdestrian_street1
                core = file.replace('_clip.npy', '').lower()
                path_mapping[core] = os.path.join(root, file)

    # 2. Read the original CSV
    df = pd.read_csv(old_csv_path)
    new_rows = []
    
    print("开始精准匹配...")
    for index, row in df.iterrows():
        old_path = row['path']
        label = row['label']
        old_fn = os.path.basename(old_path).lower()

        # Extract the video ID by removing the prefix and _i3d_X.npy suffix
        # Example: msad_normal_pedestrian_street1_i3d_0.npy -> pedestrian_street1
        core_match = re.split(r'_i3d_\d+', old_fn)[0]
        # core_match = core_match.replace('msad_normal_', '')  # Only for names with this prefix

        # Build candidate names for matching
        # Handle the spelling variant 'perdestrian'
        candidates = [
            core_match,
            core_match.replace('pedestrian', 'perdestrian'), # Correct the spelling
            core_match.replace('warehouse', 'warehouse_'),   # Handle joined names such as warehouse23
        ]
        
        found = False
        for cand in candidates:
            if cand in path_mapping:
                new_rows.append({'path': path_mapping[cand], 'label': label})
                found = True
                break
        
        if not found:
            # Report unmatched files for inspection
            print(f"❌ 依旧无法匹配: {old_fn}")
            # Show a similar filename for debugging
            similar = [k for k in path_mapping.keys() if core_match[:5] in k][:2]
            print(f"   建议检查磁盘文件名是否为: {similar}")

    # 3. Remove duplicates and save
    new_df = pd.DataFrame(new_rows).drop_duplicates().reset_index(drop=True)
    new_df.to_csv(new_csv_path, index=False)
    
    print(f"\n处理完成！")
    print(f"成功转换了 {len(new_df)} 个视频的路径。")

# Configuration
ROOT_DIR = "/home/ma-user/work/datasets/MSAD/CLIP_features_pool_crop10"
OLD_CSV = "ssm_ood/list/MSAD/MSAD_I3D_WS_Test.csv" 
NEW_CSV = "ssm_ood/list/MSAD/MSAD_CLIP_WS_Test.csv"

generate_new_csv(OLD_CSV, NEW_CSV, ROOT_DIR)