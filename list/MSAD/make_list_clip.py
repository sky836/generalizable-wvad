import pandas as pd
import os
import re

def generate_new_csv(old_csv_path, new_csv_path, root_dir):
    # 1. 深度扫描磁盘，建立【核心名 -> 完整路径】的映射
    print("正在建立磁盘文件索引...")
    path_mapping = {}
    for root, dirs, files in os.walk(root_dir):
        for file in files:
            if file.endswith('.npy'):
                # 提取文件名去掉 _clip.npy 的部分
                # 例如: 'perdestrian_street1_clip.npy' -> 'perdestrian_street1'
                core = file.replace('_clip.npy', '').lower()
                path_mapping[core] = os.path.join(root, file)

    # 2. 读取旧 CSV
    df = pd.read_csv(old_csv_path)
    new_rows = []
    
    print("开始精准匹配...")
    for index, row in df.iterrows():
        old_path = row['path']
        label = row['label']
        old_fn = os.path.basename(old_path).lower()

        # 提取旧文件名的核心部分：去掉 _i3d_X.npy 及其之前的部分
        # 例如: 'msad_normal_pedestrian_street1_i3d_0.npy' -> 'pedestrian_street1'
        core_match = re.split(r'_i3d_\d+', old_fn)[0]
        # core_match = core_match.replace('msad_normal_', '')  # 取决于前缀有没有msad_normal_

        # 定义尝试匹配的候选词
        # 增加对拼写错误 'perdestrian' 的自动纠正
        candidates = [
            core_match,
            core_match.replace('pedestrian', 'perdestrian'), # 修正拼写错误
            core_match.replace('warehouse', 'warehouse_'),   # 防止 warehouse23 这种连体字
        ]
        
        found = False
        for cand in candidates:
            if cand in path_mapping:
                new_rows.append({'path': path_mapping[cand], 'label': label})
                found = True
                break
        
        if not found:
            # 如果还找不到，打印出来分析
            print(f"❌ 依旧无法匹配: {old_fn}")
            # 打印一个相近的例子协助调试
            similar = [k for k in path_mapping.keys() if core_match[:5] in k][:2]
            print(f"   建议检查磁盘文件名是否为: {similar}")

    # 3. 去重保存
    new_df = pd.DataFrame(new_rows).drop_duplicates().reset_index(drop=True)
    new_df.to_csv(new_csv_path, index=False)
    
    print(f"\n处理完成！")
    print(f"成功转换了 {len(new_df)} 个视频的路径。")

# 配置
ROOT_DIR = "/home/ma-user/work/datasets/MSAD/CLIP_features_pool_crop10"
OLD_CSV = "ssm_ood/list/MSAD/MSAD_I3D_WS_Test.csv" 
NEW_CSV = "ssm_ood/list/MSAD/MSAD_CLIP_WS_Test.csv"

generate_new_csv(OLD_CSV, NEW_CSV, ROOT_DIR)