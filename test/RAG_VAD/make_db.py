import pandas as pd
import numpy as np
import faiss
import os
from tqdm import tqdm

# --- Configuration ---
INPUT_CSV = 'aggregated_video_scores.csv'
SCORE_THRESHOLD = 0.0001
# Set the root directory for the original features
# Use an empty string for absolute video paths
PATH_PREFIX = "" 

# 1. Load and filter the data
df = pd.read_csv(INPUT_CSV)
high_risk_df = df[df['frame_mean'] < SCORE_THRESHOLD].copy().reset_index(drop=True)
print(f"筛选出高风险帧数量: {len(high_risk_df)}")

# 2. Extract feature vectors
features_list = []
valid_indices = []

print("开始提取原始特征向量...")
for idx, row in tqdm(high_risk_df.iterrows(), total=len(high_risk_df)):
    # Build the path to the first augmented view (__0.npy) as the representative feature
    # Alternatively, average features across all views
    raw_feat_path = f"{row['video_path']}__5.npy" 
    
    if os.path.exists(raw_feat_path):
        try:
            # Load the .npy array of shape (T, C)
            feat_data = np.load(raw_feat_path)
            frame_idx = int(row['frame_index'])
            
            # Extract the vector for the selected frame
            if frame_idx < len(feat_data):
                vector = feat_data[frame_idx]
                features_list.append(vector)
                valid_indices.append(idx)
        except Exception as e:
            print(f"读取失败 {raw_feat_path}: {e}")

# Keep only rows with valid features
final_metadata = high_risk_df.iloc[valid_indices].copy().reset_index(drop=True)
feature_matrix = np.array(features_list).astype('float32')

# 3. Build the FAISS index
dimension = feature_matrix.shape[1]  # Feature dimension, e.g., 1024
# For normalized features, L2 distance and cosine similarity give the same ranking
index = faiss.IndexFlatL2(dimension) 

# Add the features to the index
index.add(feature_matrix)
print(f"FAISS 索引构建完成，总数: {index.ntotal}")

# 4. Save the database
# Save the index file
faiss.write_index(index, "low_risk_features.index")
# Save metadata to map retrieved IDs to videos and frames
final_metadata.to_csv("low_risk_metadata.csv", index=False)

print("数据库已保存：high_risk_features.index 和 high_risk_metadata.csv")