import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
import seaborn as sns

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman"] + plt.rcParams["font.serif"]

# 1. Load the CSV file
# csv_path = 'list/UCF/ucf_CLIP_rgb.csv'  # Set the input filename
# csv_path = 'list/MSAD/MSAD_CLIP_WS_Train_Crop10.csv'  # Set the input filename
csv_path = 'list/XD/xd_CLIP_rgb.csv'  # Set the input filename
df = pd.read_csv(csv_path)

def clean_label(label):
    # Split the label on hyphens
    parts = label.split('-')
    # Ignore zero padding
    valid_parts = [p for p in parts if p != '0']
    
    # Return the class name for a single component, e.g., ['B1']
    if len(valid_parts) == 1:
        return valid_parts[0]
    # Return None for multiple components, e.g., ['B1', 'B2']
    else:
        return None

# Exclude multi-label samples
df['label'] = df['label'].apply(clean_label)
df = df.dropna(subset=['label']).copy()

# Collect classes, excluding Normal if only the 13 anomaly classes are needed
classes = df['label'].unique()
print(f"检测到类别: {classes}")

class_prototypes = {}

# 2. Average features within each class to obtain its prototype
print("正在计算各类别中心特征...")
for cls in classes:
    paths = df[df['label'] == cls]['path'].tolist()
    features = []
    for p in paths:
        try:
            feat = np.load(p).astype(np.float32)
            if feat.ndim > 1:
                feat = np.mean(feat, axis=0)
            
            # Apply L2 normalization so each video contributes equally to its class prototype
            feat_flat = feat.flatten()
            norm = np.linalg.norm(feat_flat)
            if norm > 1e-8:
                feat_flat = feat_flat / norm
            
            features.append(feat_flat)
        except Exception as e:
            print(f"加载失败: {p}, 错误: {e}")
    
    if features:
        class_prototypes[cls] = np.mean(features, axis=0)

# Stack prototypes into a [13, Feature_Dim] matrix
ordered_classes = list(class_prototypes.keys())
proto_matrix = np.array([class_prototypes[c] for c in ordered_classes])

# 3. Compute the [13, 13] cosine similarity matrix
similarity_matrix = cosine_similarity(proto_matrix)

# 4. Format and report the results
sim_df = pd.DataFrame(similarity_matrix, index=ordered_classes, columns=ordered_classes)

# Print the matrix
print("\n13类异常余弦相似度矩阵:")
print(sim_df.round(3))

# Save the results as CSV for further analysis
sim_df.to_csv("class_similarity_matrix.csv")



# Set the plot style
plt.figure(figsize=(12, 10))
sns.set_theme(style="white")

# Draw the heatmap
# Colormap options include 'YlGnBu', 'viridis', and 'coolwarm'
ax = sns.heatmap(
    sim_df, 
    annot=True,            # Display values in the cells
    fmt=".2f",             # Show two decimal places
    cmap='Blues',          # Darker blue indicates greater similarity
    linewidths=.5,         # Spacing between cells
    cbar_kws={"shrink": .8} # Color bar size
)

# Set the title and axis labels
plt.title('Classes Cosine Similarity Matrix', fontsize=16)
plt.xticks(rotation=45, ha='right') # Rotate x-axis labels by 45 degrees to avoid overlap
plt.yticks(rotation=0)

# Adjust the layout to prevent clipped labels
plt.tight_layout()

# Save the figure
plt.savefig("similarity_heatmap.png", dpi=300)
print("\n热力图已保存为: similarity_heatmap.png")

# 1. Exclude self-similarity by setting the diagonal to zero
# Exclude the unit diagonal so only similarities to other classes contribute
mask = np.eye(len(sim_df), dtype=bool)
sim_matrix_no_diag = sim_df.values.copy()
sim_matrix_no_diag[mask] = 0

# 2. Sum each row
# row_sums gives the total similarity of each class to the others
row_sums = sim_matrix_no_diag.sum(axis=1)
similarity_scores = pd.Series(row_sums, index=sim_df.index).sort_values()

print("\n--- 类别独特度排名 (由独特到平庸) ---")
print(similarity_scores)

# 3. Select sets of 1, 3, 6, and 9 classes
# Select the N least similar classes by taking the smallest row sums
results = {}
for n in [1, 3, 6, 9]:
    chosen_classes = similarity_scores.head(n).index.tolist()
    results[n] = chosen_classes
    print(f"\n[Open-set 训练集] 选出的 {n} 个最独特类别:")
    print(chosen_classes)

# --- 4. Plot the ranking (optional) ---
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

# # --- 1. Preprocess the data ---
# # Exclude Normal
# plot_data = similarity_scores.drop(labels=['A'], errors='ignore')
# # Order bars by descending score
# plot_data = plot_data.sort_values(ascending=True)

# # --- 2. Set the plot style ---
# sns.set_theme(style="whitegrid") # Use a white grid background
# plt.figure(figsize=(12, 8))

# # Use a sequential palette such as mako or rocket to show magnitude
# colors = sns.color_palette("mako", len(plot_data))

# # --- 3. Draw the plot ---
# ax = sns.barplot(
#     x=plot_data.values, 
#     y=plot_data.index, 
#     palette=colors,
#     hue=plot_data.index,  # Avoid a deprecation warning
#     legend=False
# )

# # --- 4. Format the plot ---
# # Label each bar at its tip
# # for i, v in enumerate(plot_data.values):
# #     ax.text(v + 0.01, i, f'{v:.3f}', va='center', fontsize=10, fontweight='bold')

# # # Set the title and axis labels
# # plt.title('Anomaly Class Uniqueness Ranking', fontsize=16, pad=20, fontweight='bold')
# # plt.xlabel('Cumulative Cosine Similarity Score', fontsize=12)
# # plt.ylabel('Anomaly Category', fontsize=12)

# # Remove redundant borders
# # sns.despine(left=True, bottom=True)

# # Adjust the layout automatically
# plt.tight_layout()

# # --- 5. Save the plot ---
# plt.savefig("class_uniqueness_ranking.png", dpi=300, bbox_inches='tight')
# plt.savefig("class_uniqueness_ranking.svg", format='svg', bbox_inches='tight')