import torch

import matplotlib.pyplot as plt

def build_heatmap(all_B, num_experts, num_prototypes, save_path=None):
    """
    all_B: list[tensor] 或单个 tensor，每个 [N, 2]，第一列 expert_id，第二列 prototype_id
    num_experts: 专家总数
    num_prototypes: 原型总数
    """
    heatmap_matrix = torch.zeros((num_experts, num_prototypes), dtype=torch.int32)

    expert_ids = all_B[:, 0].cpu()
    proto_ids = all_B[:, 1].cpu()
    for e, p in zip(expert_ids, proto_ids):
        heatmap_matrix[e, p] += 1
    
    heatmap_matrix = torch.softmax(heatmap_matrix / 1, dim=1)   

    # plt.figure(figsize=(12, 6))
    plt.imshow(heatmap_matrix, cmap='viridis')
    plt.colorbar(label="Counts")
    # plt.xlabel("Prototype ID")
    # plt.ylabel("Expert ID")
    # plt.title("Expert-Prototype Assignment Heatmap")

    plt.savefig(save_path, format="svg")

    return heatmap_matrix


name = '88_32_woAlign'
B_matric = torch.load(f"test_results/UCF/{name}/all_B.pt")
save_path = f'test_results/UCF/{name}/all_B.svg'
heatmap_matrix = build_heatmap(B_matric, 13, 298, save_path)
torch.save(heatmap_matrix, f'test_results/UCF/{name}/{name}_B.pt')
