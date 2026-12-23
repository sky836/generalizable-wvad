import os

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import pandas as pd  # Use pandas to read CSV files

def preprocess_and_sample(data, max_samples=1000):
    if len(data.shape) == 3:
        # Reshape data from (N, T, C) to (N*T, C)
        data = data.reshape(-1, data.shape[-1])
    if data.shape[0] > max_samples:
        idx = np.random.choice(data.shape[0], max_samples, replace=False)
        data = data[idx]
    return data

def plot_tsne_from_csv(csv_path, output_name='tsne_result_cls.png', max_samples_per_video=1000):
    # 1. Read the CSV file
    # Remove header=None if the CSV has a header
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
            
        # Load features, e.g., of shape (1, 256, 512) or (256, 512)
        feat = np.load(feat_path)
        
        # Sample frames from each video to limit memory use and runtime
        feat_sampled = preprocess_and_sample(feat, max_samples=max_samples_per_video)
        
        all_features.append(feat_sampled)
        all_labels.extend([class_name] * feat_sampled.shape[0])

    # Concatenate all features
    X = np.concatenate(all_features, axis=0)
    labels = np.array(all_labels)

    print(f"Total points to plot: {X.shape[0]}, Feature Dimension: {X.shape[1]}")

    # 2. Run t-SNE
    print("Running t-SNE (this may take a while)...")
    tsne = TSNE(n_components=2, init='pca', random_state=42, perplexity=30, n_jobs=-1)
    X_tsne = tsne.fit_transform(X)

    # Color settings
    custom_colors = ['#1f77b4', '#d62728', '#2ca02c', '#ff7f0e', '#9467bd', 
                     '#8c564b', '#17becf', '#bcbd22', '#e377c2', '#7f7f7f', 
                     '#aec7e8', '#ff9896', '#98df8a']

    # 3. Visualize the results
    plt.figure(figsize=(12, 8))
    unique_labels = np.unique(labels)

    color_map = {}
    color_idx = 0
    for label in unique_labels:
        if label.lower() == 'normal':
            color_map[label] = '#1f77b4' # Gray
        else:
            color_map[label] = custom_colors[color_idx % len(custom_colors)]
            color_idx += 1
    
    # Shuffle points so classes drawn last do not obscure earlier classes
    indices = np.arange(X_tsne.shape[0])
    np.random.seed(42)
    np.random.shuffle(indices)
    
    X_plot = X_tsne[indices]
    labels_plot = labels[indices]
    
    for label in unique_labels:
        mask = labels_plot == label
        # Draw normal samples below anomalous samples (zorder 1 and 2, respectively)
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

# --- Run ---
# Set the CSV path
csv_file_path = 'list/UCF/ucf_CLIP_rgbtest.csv' 
plot_tsne_from_csv(csv_file_path, max_samples_per_video=1000)