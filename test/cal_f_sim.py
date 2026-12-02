import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
import seaborn as sns

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman"] + plt.rcParams["font.serif"]

# 1. 加载 CSV 文件
# csv_path = 'list/UCF/ucf_CLIP_rgb.csv'  # 替换为你的文件名
# csv_path = 'list/MSAD/MSAD_CLIP_WS_Train_Crop10.csv'  # 替换为你的文件名
csv_path = 'list/XD/xd_CLIP_rgb.csv'  # 替换为你的文件名
df = pd.read_csv(csv_path)

def clean_label(label):
    # 将标签按 '-' 分割
    parts = label.split('-')
    # 提取非 '0' 的有效部分
    valid_parts = [p for p in parts if p != '0']
    
    # 如果有效部分只有一个（比如 ['B1']），则它是单类，返回该类名
    if len(valid_parts) == 1:
        return valid_parts[0]
    # 如果有效部分超过一个（比如 ['B1', 'B2']），则是复合类，返回 None
    else:
        return None

# 过滤掉多类标签
df['label'] = df['label'].apply(clean_label)
df = df.dropna(subset=['label']).copy()

# 获取所有异常类别（排除 Normal，如果你只想算那13类的话）
classes = df['label'].unique()
print(f"检测到类别: {classes}")

class_prototypes = {}

# 2. 计算每个类别的平均特征 (Class Prototype)
print("正在计算各类别中心特征...")
for cls in classes:
    paths = df[df['label'] == cls]['path'].tolist()
    features = []
    for p in paths:
        try:
            feat = np.load(p).astype(np.float32)
            if feat.ndim > 1:
                feat = np.mean(feat, axis=0)
            
            # 【新增】L2 归一化，确保每个视频对类中心的贡献权重一致
            feat_flat = feat.flatten()
            norm = np.linalg.norm(feat_flat)
            if norm > 1e-8:
                feat_flat = feat_flat / norm
            
            features.append(feat_flat)
        except Exception as e:
            print(f"加载失败: {p}, 错误: {e}")
    
    if features:
        class_prototypes[cls] = np.mean(features, axis=0)

# 转换为矩阵形式 [13, Feature_Dim]
ordered_classes = list(class_prototypes.keys())
proto_matrix = np.array([class_prototypes[c] for c in ordered_classes])

# 3. 计算余弦相似度矩阵 [13, 13]
similarity_matrix = cosine_similarity(proto_matrix)

# 4. 整理并输出结果
sim_df = pd.DataFrame(similarity_matrix, index=ordered_classes, columns=ordered_classes)

# 打印矩阵
print("\n13类异常余弦相似度矩阵:")
print(sim_df.round(3))

# 保存到 CSV 方便后续分析
sim_df.to_csv("class_similarity_matrix.csv")



# 设置绘图风格
plt.figure(figsize=(12, 10))
sns.set_theme(style="white")

# 绘制热力图
# cmap 可以选 'YlGnBu', 'viridis', 'coolwarm' 等
ax = sns.heatmap(
    sim_df, 
    annot=True,            # 在格子里显示数值
    fmt=".2f",             # 保留两位小数
    cmap='Blues',          # 颜色方案：蓝色越深代表相似度越高
    linewidths=.5,         # 格子之间的间距
    cbar_kws={"shrink": .8} # 侧边颜色条的大小
)

# 设置标题和标签
plt.title('Classes Cosine Similarity Matrix', fontsize=16)
plt.xticks(rotation=45, ha='right') # X轴标签倾斜45度，防止重叠
plt.yticks(rotation=0)

# 自动调整布局，防止标签被切掉
plt.tight_layout()

# 保存图片
plt.savefig("similarity_heatmap.png", dpi=300)
print("\n热力图已保存为: similarity_heatmap.png")

# 1. 剔除自身相似度（将对角线设为 0）
# 因为对角线永远是 1.0，不剔除的话会干扰对“与其他类相似度”的判断
mask = np.eye(len(sim_df), dtype=bool)
sim_matrix_no_diag = sim_df.values.copy()
sim_matrix_no_diag[mask] = 0

# 2. 按行求和
# row_sums 衡量了每个类别与其他类别的总相似度
row_sums = sim_matrix_no_diag.sum(axis=1)
similarity_scores = pd.Series(row_sums, index=sim_df.index).sort_values()

print("\n--- 类别独特度排名 (由独特到平庸) ---")
print(similarity_scores)

# 3. 根据你的逻辑自动选出 1, 3, 6, 9 类
# 你的逻辑：选出最不相似的类别，即 row_sum 最小的前 N 个
results = {}
for n in [1, 3, 6, 9]:
    chosen_classes = similarity_scores.head(n).index.tolist()
    results[n] = chosen_classes
    print(f"\n[Open-set 训练集] 选出的 {n} 个最独特类别:")
    print(chosen_classes)

# --- 4. 可视化排名 (可选) ---
import matplotlib.pyplot as plt
import seaborn as sns

plot_data = similarity_scores.drop(labels=['A'], errors='ignore')

plt.figure(figsize=(6, 6))
sns.barplot(x=plot_data.values, y=plot_data.index, palette='viridis')
# plt.title('Total Similarity Score (Excluding Self)')
# plt.xlabel('Sum of Cosine Similarity with Other Classes')
# plt.ylabel('Anomaly Class')
plt.tight_layout()
plt.savefig("class_uniqueness_ranking.png", dpi=300)
plt.savefig("class_uniqueness_ranking.svg", format='svg', bbox_inches='tight')
# import matplotlib.pyplot as plt
# import seaborn as sns

# # --- 1. 数据预处理 ---
# # 排除 Normal 项
# plot_data = similarity_scores.drop(labels=['A'], errors='ignore')
# # 确保数据按得分从高到低排序，这样条形图更有序
# plot_data = plot_data.sort_values(ascending=True)

# # --- 2. 样式设置 ---
# sns.set_theme(style="whitegrid") # 设置白色网格背景
# plt.figure(figsize=(12, 8))

# # 使用色彩渐变 (mako 或 rocket 通常比 viridis 在表达“程度”时更高级)
# colors = sns.color_palette("mako", len(plot_data))

# # --- 3. 绘图 ---
# ax = sns.barplot(
#     x=plot_data.values, 
#     y=plot_data.index, 
#     palette=colors,
#     hue=plot_data.index,  # 规避未来版本的警告
#     legend=False
# )

# # --- 4. 美化细节 ---
# # 在条形末端添加数值标签
# # for i, v in enumerate(plot_data.values):
# #     ax.text(v + 0.01, i, f'{v:.3f}', va='center', fontsize=10, fontweight='bold')

# # # 设置标题和标签
# # plt.title('Anomaly Class Uniqueness Ranking', fontsize=16, pad=20, fontweight='bold')
# # plt.xlabel('Cumulative Cosine Similarity Score', fontsize=12)
# # plt.ylabel('Anomaly Category', fontsize=12)

# # 移除冗余的边框
# # sns.despine(left=True, bottom=True)

# # 自动调整布局
# plt.tight_layout()

# # --- 5. 保存 ---
# plt.savefig("class_uniqueness_ranking.png", dpi=300, bbox_inches='tight')
# plt.savefig("class_uniqueness_ranking.svg", format='svg', bbox_inches='tight')