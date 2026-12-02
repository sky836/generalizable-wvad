import pandas as pd
import torch

import matplotlib.pyplot as plt
import numpy as np

# 读取张量
name = 'MOME_1attn_0_001alpha_seed2026_1e_2ba_1e_5diff_lr1e_4_ms0_5_1/A_matrix'
tensor = torch.load(f"test_results/UCF/{name}/A.pt")

# 如果是 GPU 张量，先转 CPU
tensor = tensor.cpu().numpy()

# 可视化（比如显示成热力图）
plt.figure(figsize=(16, 4)) 
plt.imshow(tensor, cmap='viridis', aspect='auto')
plt.colorbar()
plt.savefig(f"test_results/UCF/{name}/A.svg", format="svg")
# plt.savefig(f"test_results/UCF/{name}/A",  dpi=300)

# # 保存为 CSV 文件
np.savetxt(f"test_results/UCF/{name}/A.csv", tensor, delimiter=",")


# tensor = torch.load(f'test_results/UCF/{name}/{name}_B.pt').cpu().numpy()

num_experts, num_prototypes = tensor.shape
top_k = 30

records = []             # 存带分数的
index_matrix = []        # 存不带分数的二维矩阵

for expert_id in range(num_experts):
    scores = tensor[expert_id]
    # 找到Top-K索引（不完全排序）
    top_indices = np.argpartition(-scores, top_k)[:top_k]
    # 再按分数从大到小排序
    top_indices = top_indices[np.argsort(-scores[top_indices])]
    top_scores = scores[top_indices]
    
    # 保存带分数的
    for rank, (proto_id, score) in enumerate(zip(top_indices, top_scores), 1):
        records.append({
            "expert_id": expert_id,
            "rank": rank,
            "prototype_id": proto_id,
            "score": score
        })
    
    # 保存不带分数的（只要索引）
    index_matrix.append(top_indices)

# 保存 CSV1：带分数
df_scores = pd.DataFrame(records)
df_scores.to_csv(f"test_results/UCF/{name}/top30_with_scores.csv", index=False)

# 保存 CSV2：不带分数的二维矩阵
index_matrix = np.array(index_matrix)  # [num_experts, top_k]
np.savetxt(f"test_results/UCF/{name}/top30_indices.csv", index_matrix, fmt="%d", delimiter=",")

print("已保存：")
print(" - A_top10_with_scores.csv (带分数)")
print(" - A_top10_indices.csv (二维索引矩阵)")