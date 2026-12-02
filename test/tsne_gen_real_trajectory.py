import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import glob
import os
import imageio  # 如果没有安装，请 pip install imageio

# 1. 配置路径
save_dir = 'samples_test'
real_feat_path = 'extracted_features.npy'
output_plot_dir = 'tsne_plots'
os.makedirs(output_plot_dir, exist_ok=True)

# 2. 加载真实特征并预处理
real_f = np.load(real_feat_path)
if len(real_f.shape) == 3:
    real_f = real_f.reshape(-1, real_f.shape[-1])

# 为了绘图清晰，取子集（建议 500 个点）
def get_samples(data, n=500):
    if data.shape[0] > n:
        idx = np.random.choice(data.shape[0], n, replace=False)
        return data[idx]
    return data

real_f_sub = get_samples(real_f)

# 3. 获取文件并进行【数值排序】
files = glob.glob(os.path.join(save_dir, 'gen_Anomaly_real_*.npy'))
# 关键：使用 lambda 提取文件名中的数字进行整数排序
files.sort(key=lambda x: int(os.path.basename(x).split('_')[-1].split('.')[0]))

print(f"找到 {len(files)} 个文件，开始绘制 t-SNE...")

gif_images = [] # 用于存储 GIF 帧的容器

# 4. 循环处理并绘图
for i, file_path in enumerate(files):
    gen_f = np.load(file_path)
    if len(gen_f.shape) == 3:
        gen_f = gen_f.reshape(-1, gen_f.shape[-1])
    
    gen_f_sub = get_samples(gen_f)
    
    # 合并数据进行 t-SNE 计算
    X = np.concatenate([real_f_sub, gen_f_sub], axis=0)
    labels = ['Real'] * len(real_f_sub) + ['Generated'] * len(gen_f_sub)
    
    # 使用 PCA 预降维提高速度和稳定性
    X_pca = PCA(n_components=min(50, X.shape[1])).fit_transform(X)
    tsne = TSNE(n_components=2, random_state=42, init='pca', learning_rate='auto')
    X_embedded = tsne.fit_transform(X_pca)
    
    # 5. 绘图
    plt.figure(figsize=(10, 7))
    mask_real = np.array(labels) == 'Real'
    mask_gen = np.array(labels) == 'Generated'
    
    plt.scatter(X_embedded[mask_real, 0], X_embedded[mask_real, 1], 
                c='#1f77b4', label='Real Normal', alpha=0.4, s=25)
    plt.scatter(X_embedded[mask_gen, 0], X_embedded[mask_gen, 1], 
                c='#ff7f0e', label=f'Sampling Step {i}', alpha=0.7, s=25)
    
    plt.title(f"Diffusion Sampling Trajectory | Step: {i}")
    plt.legend(loc='upper right')
    
    # 保存单帧图片
    frame_path = os.path.join(output_plot_dir, f'tsne_step_{i:03d}.png')
    plt.savefig(frame_path)
    
    # 读取图片内容到内存用于合成 GIF
    gif_images.append(imageio.imread(frame_path))
    
    plt.close()
    
    if i % 5 == 0:
        print(f"Progress: {i}/{len(files)}")

# 6. 合成 GIF 并保存到输出目录
gif_save_path = os.path.join(output_plot_dir, 'sampling_process.gif')
print(f"正在合成 GIF: {gif_save_path} ...")
# duration 是每一帧的持续时间（秒），fps=10 约等于 duration=0.1
imageio.mimsave(gif_save_path, gif_images, duration=0.15) 

print("完成！你可以在 tsne_plots 目录下查看所有图片和生成的 GIF 动画。")