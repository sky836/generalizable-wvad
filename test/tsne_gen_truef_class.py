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
    # 1. List all .npy files
    file_paths = glob.glob(os.path.join(data_dir, "*.npy"))
    
    all_features = []
    all_labels = []
    
    print("Loading features...")
    for path in file_paths:
        class_name = os.path.basename(path).replace('feature_', '').replace('.npy', '')
        # Load features of shape (N, 256, 512)
        feat = np.load(path)
        
        # Option A: Average the 256 frame features per video to obtain (N, 512)
        # Each point represents one video
        # feat_reduced = np.mean(feat, axis=1) 
        feat_reduced = preprocess_and_sample(feat)
        
        # Option B: Flatten to (N*256, 512) to show the distribution of all frames
        # With 255 videos this yields about 65,000 points, making t-SNE slow
        # feat_reduced = feat.reshape(-1, 512)
        
        all_features.append(feat_reduced)
        all_labels.extend([class_name] * feat_reduced.shape[0])

    # Combine the data
    X = np.concatenate(all_features, axis=0)
    labels = np.array(all_labels)

    print(f"Total samples: {X.shape[0]}, Dimensions: {X.shape[1]}")

    # 2. Run t-SNE
    print("Running t-SNE (this may take a while)...")
    tsne = TSNE(n_components=2, init='pca', random_state=42, perplexity=30)
    X_tsne = tsne.fit_transform(X)

    custom_colors = [
    '#1f77b4',  # Blue
    '#d62728',  # Red
    '#2ca02c',  # Green
    '#ff7f0e',  # Orange
    '#9467bd',  # Purple
    '#8c564b',  # Brown
    '#17becf',  # Cyan
    '#bcbd22',  # Olive
    '#e377c2',  # Pink
    '#7f7f7f',  # Gray
    '#aec7e8',  # Light blue
    '#ff9896',  # Light red
    '#98df8a',  # Light green
]

    # 3. Visualize the results
    plt.figure(figsize=(12, 8))
    unique_labels = np.unique(labels)

    color_map = {}
    color_idx = 0
    for label in unique_labels:
        if label == 'Normal':
            color_map[label] = '#d3d3d3' # Light gray background
        else:
            # Cycle through colors to support more than 13 classes
            color_map[label] = custom_colors[color_idx]
            color_idx += 1
    
    # Set the color mapping
    # cmap = plt.get_cmap('tab20') # Use a larger palette
    # colors_map = {label: cmap(i % 20) for i, label in enumerate(unique_labels)}
    # if 'Normal' in colors_map:
    #     colors_map['Normal'] = (0.5, 0.5, 0.5, 0.5) # Translucent gray
            
    indices = np.arange(X_tsne.shape[0])
    np.random.seed(42) # Make the shuffled plotting order reproducible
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
            s=25,               # Marker size
            alpha=0.7,          # An opacity of 0.7 reveals density where points overlap
            edgecolors='white', # Add white outlines to distinguish individual points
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

# Run the example
data_dir = 'test_results/UCF/clip_f_test_cls' # Feature directory
plot_tsne_for_categories(data_dir)