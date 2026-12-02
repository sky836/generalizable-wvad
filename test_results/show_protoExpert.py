import pandas as pd
import torch

import matplotlib.pyplot as plt
import numpy as np

# 读取数据
df = pd.read_csv('test_results/UCF/88_32/prototypes/expert_frames.csv')
expert_id = df['expert_id'].values
proto_id = df['proto_id'].values

name = '88_32/A_matrix'
A = torch.load(f"test_results/UCF/{name}/A.pt")
A_v, A_i = A.topk(1, dim=-1)

# 只保留 A_i 中的 proto_id
A_i = A_i.squeeze().cpu().numpy()
# A_i = 63
mask = np.isin(proto_id, A_i)
expert_id = expert_id[mask]
proto_id = proto_id[mask]

unique_proto = np.unique(proto_id)

# 遍历每个 proto_id 单独画图
for pid in unique_proto:
    mask = proto_id == pid
    x = expert_id[mask]
    y = proto_id[mask]

    plt.figure(figsize=(6, 4))
    # 在 y 上加随机扰动，避免散点完全重合
    jitter_y = y + np.random.uniform(-0.2, 0.2, size=len(y))
    jitter_x = x + np.random.uniform(-0.2, 0.2, size=len(x))

    plt.scatter(jitter_x, jitter_y, alpha=0.7, label=f"proto_id {pid}")
    plt.xlabel("Expert ID")
    plt.ylabel("Proto ID (with jitter)")
    plt.title(f"Scatter Plot for proto_id {pid}")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)

    x_min, x_max, y_min, y_max = jitter_x.min()-1, jitter_x.max()+1, jitter_y.min()-1, jitter_y.max()+1
    plt.xlim(x_min, x_max)
    plt.ylim(y_min, y_max)

    # 保存图像
    plt.savefig(f"test_results/UCF/88_32/prototypes/proto_{pid}_scatter.png", dpi=300)
    plt.close()



"""
# 添加随机扰动（避免点重叠）
jitter = 0
expert_jitter = expert_id + np.random.uniform(-jitter, jitter, size=len(expert_id))
proto_jitter = proto_id + np.random.uniform(-jitter, jitter, size=len(proto_id))

# 映射 proto_id 到唯一的颜色类别
proto2color = {pid: idx for idx, pid in enumerate(unique_proto)}
color_class = np.array([proto2color[pid] for pid in proto_id])

# 生成 DataFrame（保存三列数据）
plot_df = pd.DataFrame({
    "expert_id_jitter": expert_jitter,
    "proto_id_jitter": proto_jitter,
    "color_class": color_class,
    "proto_id": proto_id  # 方便做图例
})

# 画散点图
plt.figure(figsize=(10, 8))
scatter = plt.scatter(plot_df["expert_id_jitter"], plot_df["proto_id_jitter"],
                      c=plot_df["color_class"], cmap="tab20", alpha=0.7, s=40)

# 设置图例：proto_id → 颜色
handles, labels = scatter.legend_elements(num=len(unique_proto))
plt.legend(handles, unique_proto, title="Proto ID", bbox_to_anchor=(1.05, 1), loc="upper left")

plt.xlabel("Expert ID (jittered)")
plt.ylabel("Proto ID (jittered)")
plt.title(f"Expert-Proto Scatter ({name})")
plt.tight_layout()
plt.savefig(f"test_results/UCF/{name}/expert_proto_scatter.png", dpi=300)
# plot_df.to_csv(f"test_results/UCF/{name}/expert_proto_scatter.csv", index=False)
"""