import faiss
import pandas as pd
import numpy as np

# 加载索引
index = faiss.read_index("high_risk_features.index")

# 加载元数据（这个表记录了索引里每一行对应的视频路径和帧号）
meta = pd.read_csv("high_risk_metadata.csv")

print(f"当前数据库共有 {index.ntotal} 条异常特征。")

# 假设 query_vector 是你的新特征，形状必须是 (1, 维度)
# 如果是单向量，需要用 reshape(1, -1)
query_vector = np.load('/home/ma-user/work/datasets/ucf/UCFClipFeatures/Abuse/Abuse001_x264__5.npy')[16]
query_vector = query_vector.astype('float32').reshape(1, -1)

# k 是你想找的最相似的特征个数
k = 5 
distances, indices = index.search(query_vector, k)

# distances: 相似度距离（L2 距离越小越像，余弦相似度越大越像）
# indices: 匹配到的索引 ID

print("\n--- 检索结果 ---")
for i, dist in enumerate(distances[0]):
    idx = indices[0][i]
    
    if idx == -1: # 如果库里数据不足k个，会返回-1
        continue
        
    # 根据索引 ID 从元数据中提取信息
    result_row = meta.iloc[idx]
    
    print(f"排名 {i+1}:")
    print(f"  视频路径: {result_row['video_path']}")
    print(f"  帧索引: {result_row['frame_index']}")
    print(f"  原始异常分数: {result_row['frame_mean']:.4f}")
    print(f"  检索距离 (L2): {dist:.4f}")
    print("-" * 20)