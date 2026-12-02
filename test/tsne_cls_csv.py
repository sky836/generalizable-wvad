import os

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import pandas as pd  # 引入 pandas 处理 csv

def preprocess_and_sample(data, max_samples=1000):
    if len(data.shape) == 3:
        # data 原本是 (N, T, C)，转换为 (N*T, C)
        data = data.reshape(-1, data.shape[-1])
    if data.shape[0] > max_samples:
        idx = np.random.choice(data.shape[0], max_samples, replace=False)
        data = data[idx]
    return data

def plot_tsne_from_csv(csv_path, output_name='tsne_result_cls.png', max_samples_per_video=1000):
    # 1. 读取 CSV 文件
    # 假设你的 CSV 是没有表头的，如果有表头请去掉 header=None
    df = pd.read_csv(csv_path, header=None, names=['path', 'label'])
    
    all_features = []
    all_labels = []
    
    print(f"Loading features from {csv_path}...")
    
    for index, row in df.iterrows():
        feat_path = row['path']
        class_name = row['label']
        
        if not os.path.exists(feat_path):
            print(f"Warning: File {feat_path} not found, skipping...")
            continue
            
        # 加载特征 (例如形状为 (1, 256, 512) 或 (256, 512))
        feat = np.load(feat_path)
        
        # 预处理：每个视频采样部分帧，防止内存爆炸和计算过慢
        feat_sampled = preprocess_and_sample(feat, max_samples=max_samples_per_video)
        
        all_features.append(feat_sampled)
        all_labels.extend([class_name] * feat_sampled.shape[0])

    # 合并所有特征
    X = np.concatenate(all_features, axis=0)
    labels = np.array(all_labels)

    print(f"Total points to plot: {X.shape[0]}, Feature Dimension: {X.shape[1]}")

    # 2. 运行 t-SNE
    print("Running t-SNE (this may take a while)...")
    tsne = TSNE(n_components=2, init='pca', random_state=42, perplexity=30, n_jobs=-1)
    X_tsne = tsne.fit_transform(X)

    # 颜色配置
    custom_colors = ['#1f77b4', '#d62728', '#2ca02c', '#ff7f0e', '#9467bd', 
                     '#8c564b', '#17becf', '#bcbd22', '#e377c2', '#7f7f7f', 
                     '#aec7e8', '#ff9896', '#98df8a']

    # 3. 可视化
    plt.figure(figsize=(12, 8))
    unique_labels = np.unique(labels)

    color_map = {}
    color_idx = 0
    for label in unique_labels:
        if label.lower() == 'normal':
            color_map[label] = '#1f77b4' # 灰色
        else:
            color_map[label] = custom_colors[color_idx % len(custom_colors)]
            color_idx += 1
    
    # 打乱点的顺序，防止后画的类别完全遮盖先画的类别
    indices = np.arange(X_tsne.shape[0])
    np.random.seed(42)
    np.random.shuffle(indices)
    
    X_plot = X_tsne[indices]
    labels_plot = labels[indices]
    
    for label in unique_labels:
        mask = labels_plot == label
        # 正常样本放在底层 (zorder=1)，异常样本放在顶层 (zorder=2)
        z_order = 1 if label.lower() == 'normal' else 2
        
        plt.scatter(
            X_plot[mask, 0], 
            X_plot[mask, 1], 
            c=color_map[label], 
            label=label, 
            s=20, 
            alpha=0.6, 
            edgecolors='white', 
            linewidths=0.2,
            zorder=z_order
        )

    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', markerscale=1.5)
    plt.title('t-SNE Visualization: Video Features by CSV Annotation')
    plt.xlabel('t-SNE dimension 1')
    plt.ylabel('t-SNE dimension 2')
    plt.tight_layout()
    
    plt.savefig(output_name, dpi=300)
    print(f"Result saved to {output_name}")

# --- 执行 ---
# 替换为你的 csv 文件路径
csv_file_path = 'list/UCF/ucf_CLIP_rgbtest.csv' 
plot_tsne_from_csv(csv_file_path, max_samples_per_video=1000)