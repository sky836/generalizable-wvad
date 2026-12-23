import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import glob
import os
import imageio  # Install imageio with pip if needed

# 1. Configure paths
save_dir = 'samples_test'
real_feat_path = 'extracted_features.npy'
output_plot_dir = 'tsne_plots'
os.makedirs(output_plot_dir, exist_ok=True)

# 2. Load and preprocess real features
real_f = np.load(real_feat_path)
if len(real_f.shape) == 3:
    real_f = real_f.reshape(-1, real_f.shape[-1])

# Plot a subset of about 500 points for clarity
def get_samples(data, n=500):
    if data.shape[0] > n:
        idx = np.random.choice(data.shape[0], n, replace=False)
        return data[idx]
    return data

real_f_sub = get_samples(real_f)

# 3. List files in numerical order
files = glob.glob(os.path.join(save_dir, 'gen_Anomaly_real_*.npy'))
# Use a lambda to extract and sort by the integer in each filename
files.sort(key=lambda x: int(os.path.basename(x).split('_')[-1].split('.')[0]))

print(f"找到 {len(files)} 个文件，开始绘制 t-SNE...")

gif_images = [] # Collect frames for the GIF

# 4. Process and plot each file
for i, file_path in enumerate(files):
    gen_f = np.load(file_path)
    if len(gen_f.shape) == 3:
        gen_f = gen_f.reshape(-1, gen_f.shape[-1])
    
    gen_f_sub = get_samples(gen_f)
    
    # Combine features for t-SNE
    X = np.concatenate([real_f_sub, gen_f_sub], axis=0)
    labels = ['Real'] * len(real_f_sub) + ['Generated'] * len(gen_f_sub)
    
    # Apply PCA first for speed and stability
    X_pca = PCA(n_components=min(50, X.shape[1])).fit_transform(X)
    tsne = TSNE(n_components=2, random_state=42, init='pca', learning_rate='auto')
    X_embedded = tsne.fit_transform(X_pca)
    
    # 5. Plot the results
    plt.figure(figsize=(10, 7))
    mask_real = np.array(labels) == 'Real'
    mask_gen = np.array(labels) == 'Generated'
    
    plt.scatter(X_embedded[mask_real, 0], X_embedded[mask_real, 1], 
                c='#1f77b4', label='Real Normal', alpha=0.4, s=25)
    plt.scatter(X_embedded[mask_gen, 0], X_embedded[mask_gen, 1], 
                c='#ff7f0e', label=f'Sampling Step {i}', alpha=0.7, s=25)
    
    plt.title(f"Diffusion Sampling Trajectory | Step: {i}")
    plt.legend(loc='upper right')
    
    # Save the current frame
    frame_path = os.path.join(output_plot_dir, f'tsne_step_{i:03d}.png')
    plt.savefig(frame_path)
    
    # Load the image into memory for GIF assembly
    gif_images.append(imageio.imread(frame_path))
    
    plt.close()
    
    if i % 5 == 0:
        print(f"Progress: {i}/{len(files)}")

# 6. Assemble the GIF and save it to the output directory
gif_save_path = os.path.join(output_plot_dir, 'sampling_process.gif')
print(f"正在合成 GIF: {gif_save_path} ...")
# Frame duration is in seconds, so 10 fps corresponds to 0.1 seconds per frame
imageio.mimsave(gif_save_path, gif_images, duration=0.15) 

print("完成！你可以在 tsne_plots 目录下查看所有图片和生成的 GIF 动画。")