import pandas as pd
import numpy as np
import faiss
import os
from tqdm import tqdm

# --- 配置 ---
INPUT_CSV = 'aggregated_video_scores.csv'
SCORE_THRESHOLD = 0.0001
# 假设你的原始特征存放在这个前缀路径下（根据实际情况修改）
# 如果 video_path 已经是绝对路径，则设为空字符串
PATH_PREFIX = "" 

# 1. 加载并筛选数据
df = pd.read_csv(INPUT_CSV)
high_risk_df = df[df['frame_mean'] < SCORE_THRESHOLD].copy().reset_index(drop=True)
print(f"筛选出高风险帧数量: {len(high_risk_df)}")

# 2. 提取特征向量
features_list = []
valid_indices = []

print("开始提取原始特征向量...")
for idx, row in tqdm(high_risk_df.iterrows(), total=len(high_risk_df)):
    # 构造原始增强文件的路径，通常我们取第0个增强 (__0.npy) 作为代表特征
    # 或者你可以根据逻辑修改为读取所有增强并取均值特征
    raw_feat_path = f"{row['video_path']}__5.npy" 
    
    if os.path.exists(raw_feat_path):
        try:
            # 加载 .npy 文件 (T, C)
            feat_data = np.load(raw_feat_path)
            frame_idx = int(row['frame_index'])
            
            # 提取对应帧的向量
            if frame_idx < len(feat_data):
                vector = feat_data[frame_idx]
                features_list.append(vector)
                valid_indices.append(idx)
        except Exception as e:
            print(f"读取失败 {raw_feat_path}: {e}")

# 只保留成功提取到特征的行
final_metadata = high_risk_df.iloc[valid_indices].copy().reset_index(drop=True)
feature_matrix = np.array(features_list).astype('float32')

# 3. 构建 FAISS 索引
dimension = feature_matrix.shape[1]  # 特征维度，如 1024
# 使用 L2 距离索引，如果特征归一化了，L2 等价于余弦相似度
index = faiss.IndexFlatL2(dimension) 

# 将特征加入索引
index.add(feature_matrix)
print(f"FAISS 索引构建完成，总数: {index.ntotal}")

# 4. 保存数据库
# 保存索引文件
faiss.write_index(index, "low_risk_features.index")
# 保存对应的元数据，检索到 ID 后通过这个文件找对应的视频和帧
final_metadata.to_csv("low_risk_metadata.csv", index=False)

print("数据库已保存：high_risk_features.index 和 high_risk_metadata.csv")