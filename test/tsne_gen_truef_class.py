import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import glob

def preprocess_and_sample(data, max_samples=1000):
    if len(data.shape) == 3:
        data = data.reshape(-1, data.shape[-1])
    if data.shape[0] > max_samples:
        idx = np.random.choice(data.shape[0], max_samples, replace=False)
        data = data[idx]
    return data

def plot_tsne_for_categories(data_dir, output_name='tsne_result_cls.png'):
    # 1. 获取所有.npy文件
    file_paths = glob.glob(os.path.join(data_dir, "*.npy"))
    
    all_features = []
    all_labels = []
    
    print("Loading features...")
    for path in file_paths:
        class_name = os.path.basename(path).replace('feature_', '').replace('.npy', '')
        # 加载特征 (N, 256, 512)
        feat = np.load(path)
        
        # 预处理选项 A：将每个视频的256个帧特征取平均，得到 (N, 512)
        # 这样每一个点代表一个视频
        # feat_reduced = np.mean(feat, axis=1) 
        feat_reduced = preprocess_and_sample(feat)
        
        # 预处理选项 B：如果你想看所有帧的分布，可以展平 (N*256, 512)
        # 但点数会非常多 (255*256 ≈ 6.5万个点)，会导致t-SNE极慢
        # feat_reduced = feat.reshape(-1, 512)
        
        all_features.append(feat_reduced)
        all_labels.extend([class_name] * feat_reduced.shape[0])

    # 合并数据
    X = np.concatenate(all_features, axis=0)
    labels = np.array(all_labels)

    print(f"Total samples: {X.shape[0]}, Dimensions: {X.shape[1]}")

    # 2. 运行 t-SNE
    print("Running t-SNE (this may take a while)...")
    tsne = TSNE(n_components=2, init='pca', random_state=42, perplexity=30)
    X_tsne = tsne.fit_transform(X)

    custom_colors = [
    '#1f77b4',  # 蓝
    '#d62728',  # 红
    '#2ca02c',  # 绿
    '#ff7f0e',  # 橙
    '#9467bd',  # 紫
    '#8c564b',  # 棕
    '#17becf',  # 青
    '#bcbd22',  # 橄榄黄
    '#e377c2',  # 粉
    '#7f7f7f',  # 灰
    '#aec7e8',  # 浅蓝
    '#ff9896',  # 浅红
    '#98df8a',  # 浅绿
]

    # 3. 可视化
    plt.figure(figsize=(12, 8))
    unique_labels = np.unique(labels)

    color_map = {}
    color_idx = 0
    for label in unique_labels:
        if label == 'Normal':
            color_map[label] = '#d3d3d3' # 浅灰色，作为背景
        else:
            # 循环取颜色，防止类别超过13个时报错
            color_map[label] = custom_colors[color_idx]
            color_idx += 1
    
    # 设置颜色映射
    # cmap = plt.get_cmap('tab20') # 使用支持更多颜色的colormap
    # colors_map = {label: cmap(i % 20) for i, label in enumerate(unique_labels)}
    # if 'Normal' in colors_map:
    #     colors_map['Normal'] = (0.5, 0.5, 0.5, 0.5) # 灰色半透明
            
    indices = np.arange(X_tsne.shape[0])
    np.random.seed(42) # 保证每次画图乱序结果一致
    np.random.shuffle(indices)
    
    X_plot = X_tsne[indices]
    labels_plot = labels[indices]
    
    for i, label in enumerate(unique_labels):
        mask = labels_plot == label
        z_order = 1 if label == 'Normal' else 2
        
        plt.scatter(
            X_plot[mask, 0], 
            X_plot[mask, 1], 
            c=color_map[label], 
            label=label, 
            s=25,               # 点的大小
            alpha=0.7,          # 透明度，0.7可以在重叠时看到密度
            edgecolors='white', # 加上白色边框，增加点的独立感
            linewidths=0.3,
            zorder=z_order
        )

    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', markerscale=1.5)
    plt.title('t-SNE Visualization of Video Features by Category')
    plt.xlabel('t-SNE dimension 1')
    plt.ylabel('t-SNE dimension 2')
    plt.tight_layout()
    
    plt.savefig(output_name, dpi=300)
    # plt.show()
    print(f"Result saved to {output_name}")

# 调用
data_dir = 'test_results/UCF/clip_f_test_cls' # 你的特征存放目录
plot_tsne_for_categories(data_dir)