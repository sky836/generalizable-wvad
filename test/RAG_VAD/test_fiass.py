import faiss
import pandas as pd
import numpy as np

# Load the index
index = faiss.read_index("high_risk_features.index")

# Load metadata mapping index rows to video paths and frame numbers
meta = pd.read_csv("high_risk_metadata.csv")

print(f"当前数据库共有 {index.ntotal} 条异常特征。")

# Expect query_vector to have shape (1, feature_dim)
# Use reshape(1, -1) for a single vector
query_vector = np.load('/home/ma-user/work/datasets/ucf/UCFClipFeatures/Abuse/Abuse001_x264__5.npy')[16]
query_vector = query_vector.astype('float32').reshape(1, -1)

# k is the number of nearest neighbors to retrieve
k = 5 
distances, indices = index.search(query_vector, k)

# distances: Smaller L2 distances or higher cosine similarities indicate closer matches
# indices: IDs of matching entries

print("\n--- 检索结果 ---")
for i, dist in enumerate(distances[0]):
    idx = indices[0][i]
    
    if idx == -1: # Missing neighbors have ID -1 when fewer than k entries are available
        continue
        
    # Look up the metadata for each retrieved ID
    result_row = meta.iloc[idx]
    
    print(f"排名 {i+1}:")
    print(f"  视频路径: {result_row['video_path']}")
    print(f"  帧索引: {result_row['frame_index']}")
    print(f"  原始异常分数: {result_row['frame_mean']:.4f}")
    print(f"  检索距离 (L2): {dist:.4f}")
    print("-" * 20)