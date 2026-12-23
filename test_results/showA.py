import pandas as pd
import torch

import matplotlib.pyplot as plt
import numpy as np

# Load the tensor
name = 'MOME_1attn_0_001alpha_seed2026_1e_2ba_1e_5diff_lr1e_4_ms0_5_1/A_matrix'
tensor = torch.load(f"test_results/UCF/{name}/A.pt")

# Move GPU tensors to the CPU first
tensor = tensor.cpu().numpy()

# Visualize the data, e.g., as a heatmap
plt.figure(figsize=(16, 4)) 
plt.imshow(tensor, cmap='viridis', aspect='auto')
plt.colorbar()
plt.savefig(f"test_results/UCF/{name}/A.svg", format="svg")
# plt.savefig(f"test_results/UCF/{name}/A",  dpi=300)

# # Save as CSV
np.savetxt(f"test_results/UCF/{name}/A.csv", tensor, delimiter=",")


# tensor = torch.load(f'test_results/UCF/{name}/{name}_B.pt').cpu().numpy()

num_experts, num_prototypes = tensor.shape
top_k = 30

records = []             # Save entries with scores
index_matrix = []        # Save a two-dimensional matrix without scores

for expert_id in range(num_experts):
    scores = tensor[expert_id]
    # Find the top K indices without a full sort
    top_indices = np.argpartition(-scores, top_k)[:top_k]
    # Sort the selected entries by descending score
    top_indices = top_indices[np.argsort(-scores[top_indices])]
    top_scores = scores[top_indices]
    
    # Save results with scores
    for rank, (proto_id, score) in enumerate(zip(top_indices, top_scores), 1):
        records.append({
            "expert_id": expert_id,
            "rank": rank,
            "prototype_id": proto_id,
            "score": score
        })
    
    # Save only the indices
    index_matrix.append(top_indices)

# Save CSV 1 with scores
df_scores = pd.DataFrame(records)
df_scores.to_csv(f"test_results/UCF/{name}/top30_with_scores.csv", index=False)

# Save CSV 2 as a two-dimensional matrix without scores
index_matrix = np.array(index_matrix)  # [num_experts, top_k]
np.savetxt(f"test_results/UCF/{name}/top30_indices.csv", index_matrix, fmt="%d", delimiter=",")

print("已保存：")
print(" - A_top10_with_scores.csv (带分数)")
print(" - A_top10_indices.csv (二维索引矩阵)")