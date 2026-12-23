import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import itertools
from scipy import linalg

def align_stats(source, target):
    """
    Match the mean and variance of generated features to those of real features.
    """
    # 1. Compute target statistics from real features
    target_mean = np.mean(target, axis=0)
    target_std = np.std(target, axis=0)
    
    # 2. Compute source statistics from generated features
    source_mean = np.mean(source, axis=0)
    source_std = np.std(source, axis=0)
    
    # 3. Align features: (source - source_mean) / source_std * target_std + target_mean
    # Avoid division by zero
    aligned = (source - source_mean) / (source_std + 1e-6) * target_std + target_mean
    return aligned

def minmax(gen, real):
    gen_min, gen_max = gen.min(), gen.max()
    real_min, real_max = real.min(), real.max()

    gen_f_scaled = (gen_f_n - gen_min) / (gen_max - gen_min)
    gen_f_scaled = gen_f_scaled * (real_max - real_min) + real_min

    return gen_f_scaled

def calculate_fid(act1, act2):
    """
    Compute the Fréchet Inception Distance between two feature sets.
    """
    # Compute means and covariances
    mu1, sigma1 = act1.mean(axis=0), np.cov(act1, rowvar=False)
    mu2, sigma2 = act2.mean(axis=0), np.cov(act2, rowvar=False)
    
    # Squared Euclidean distance between the means
    diff = mu1 - mu2
    ssdiff = diff.dot(diff)
    
    # Compute the matrix square root of the covariance product
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    
    # Handle imaginary components caused by numerical error
    if np.iscomplexobj(covmean):
        covmean = covmean.real
        
    # FID: squared distance between means plus Tr(sigma1 + sigma2 - 2*sqrt(sigma1*sigma2))
    fid = ssdiff + np.trace(sigma1 + sigma2 - 2.0 * covmean)
    return fid


def load_from_csv_random(csv_path, max_samples=1000, tag=None):
    df = pd.read_csv(csv_path)

    # if tag == 'Normal':
    #     df = df.iloc[820:]
    # elif tag == 'Anomaly':
    #     df = df.iloc[:820]
    if tag == 'Normal':
        df = df.loc[df['label'] == 'Normal']
    elif tag == 'Anomaly':
        df = df.loc[df['label'] != 'Normal']
    
    num_to_sample = min(len(df), max_samples)
    sampled_df = df.sample(n=num_to_sample, random_state=42)
    
    all_features = []
    for _, row in sampled_df.iterrows():
        if os.path.exists(row['path']):
            data = np.load(row['path'])
            all_features.append(data.reshape(-1, 512))
            
    return np.concatenate(all_features, axis=0) if all_features else np.array([])

def load_from_csv_by_label(csv_path, target_labels, max_samples_per_label=200, sigma_idx=None):
    df = pd.read_csv(csv_path)
    all_category_data = []

    for label in target_labels:
        subset = df[df['label'] == label]

        if sigma_idx is not None:
            subset = subset[subset['sigma_idx'] == sigma_idx]
        
        if subset.empty:
            print(f"Warning: Label '{label}' not found in CSV.")
            continue
            
        # Sample at random
        num_to_sample = min(len(subset), max_samples_per_label)
        sampled_subset = subset.sample(n=num_to_sample, random_state=42)
        
        for _, row in sampled_subset.iterrows():
            if os.path.exists(row['path']):
                data = np.load(row['path'])
                all_category_data.append(data.reshape(-1, 512))
                
    return np.concatenate(all_category_data, axis=0) if all_category_data else np.array([])

sigmas = np.exp(np.linspace(np.log(1.2), np.log(5e-2), 10))
# real_f_n = np.load('/home/ma-user/work/datasets/ucf/UCFClipFeatures/Training_Normal_Videos_Anomaly/Normal_Videos001_x264__0.npy')
# real_f_a = np.load('/home/ma-user/work/datasets/ucf/UCFClipFeatures/Abuse/Abuse001_x264__0.npy')
# gen_f_n = np.load('gen_normal_noisy_c0.npy')
# gen_f_a = np.load('gen_anomaly_noisy_c0.npy')
# gen_f_n = np.load('/data3/sunbo/datasets/UCFClipFeatures/UCFClipFeatures_sample_noisy/sample_normal_5527.npy')
# gen_f_a = np.load('/data3/sunbo/datasets/UCFClipFeatures/UCFClipFeatures_sample_noisy/sample_anomaly_0.npy')

# gen_f_n = real_f_n + np.random.randn(*real_f_n.shape) * sigmas[9]
# gen_f_a = real_f_a + np.random.randn(*real_f_a.shape) * sigmas[1]
# gen_f_n = align_stats(gen_f_n, real_f_n)
# gen_f_a = align_stats(gen_f_a, real_f_a)
# gen_f_n = minmax(gen_f_n, real_f_n)
# gen_f_a = minmax(gen_f_a, real_f_a)

np.random.seed(42)

# real_csv = 'list/UCF/ucf_CLIP_rgb_OVD.csv'
# real_csv = 'list/UCF/full/ucf_CLIP_rgb.csv'
real_csv = 'list/MSAD/sample_ovd3_list/MSAD_CLIP_WS_Train_Crop10_ovd3.csv'
# real_csv = 'list/XD/xd_CLIP_rgb_OVD.csv'
# real_csv = 'list/XD/xd_CLIP_rgb.csv'
# real_csv = 'list/UBNormal/ub_CLIP_train.csv'
# real_csv = 'list/MSAD/MSAD_CLIP_WS_Train_Crop10.csv'

id = 9
genFromreal_csv_n = f'list/MSAD/sample_ovd3_list/msad_CLIP_sample_real_ovd3.csv'
genFromreal_csv_a = f'list/MSAD/sample_ovd3_list/msad_CLIP_sample_real_ovd3.csv'
gen_normal_csv = 'list/UBNormal/ub_CLIP_generated_samples_normal_noisy.csv'
gen_anomaly_csv = 'list/UBNormal/ub_CLIP_generated_samples_anomaly_noisy.csv'

anomaly_list_g = ['Abuse', 'Assault', 'Burglary', 'RoadAccidents', 'Robbery', 'Stealing']
anomaly_list_r = ['Arrest', 'Arson', 'Explosion', 'Fighting', 'Shooting', 'Shoplifting', 'Vandalism']
anomaly_list_r_full = ['Abuse', 'Arrest', 'Arson', 'Assault',
    'Burglary', 'Explosion', 'Fighting', 'RoadAccidents',
    'Robbery', 'Shooting', 'Shoplifting', 'Stealing', 'Vandalism']
normal_list = ['Normal']
normal_list_xd = ['A']
normal_list_ub = ['normal_scene_14_scenario_6', 'normal_scene_1_scenario2_2', 'normal_scene_29_scenario_8', 'normal_scene_28_scenario_1', 'normal_scene_11_scenario_3', 'normal_scene_24_scenario_8', 'normal_scene_27_scenario_2']
anomaly_list_xd = ['B2-0-0', 'B1-0-0', 'B6-0-0']
anomaly_list_xd_gen = ['B2', 'B1', 'B6']
anomaly_list_ub = ['abnormal_scene_27_scenario_8', 'abnormal_scene_13_scenario_6', 'abnormal_scene_3_scenario_4', 'abnormal_scene_20_scenario_8', 'abnormal_scene_4_scenario_10', 'abnormal_scene_12_scenario_6', 'abnormal_scene_3_scenario_7']
anomaly_list_xd_full = [
    'B1', 'B1-0-0', 'B1-B2-0', 'B1-B2-B5', 'B1-B2-B6', 'B1-B2-G', 
    'B1-B4-0', 'B1-B5-0', 'B1-B5-B6', 'B1-B6-0', 'B1-G-0', 'B2-0-0', 
    'B2-B1-0', 'B2-B1-B5', 'B2-B5-0', 'B2-B5-G', 'B2-B6-0', 'B2-B6-B1', 
    'B2-B6-G', 'B2-G-0', 'B2-G-B1', 'B2-G-B6', 'B4-0-0', 'B4-B1-0', 
    'B4-B1-G', 'B4-B2-0', 'B4-B2-B1', 'B4-B5-B1', 'B5-0-0', 'B5-B1-0', 
    'B5-B1-B2', 'B5-B2-0', 'B6-0-0', 'B6-B2-0', 'B6-B2-G', 'B6-B4-0', 
    'B6-G-0', 'B6-G-B2', 'G', 'G-0-0', 'G-B1-0', 'G-B2-0', 'G-B2-B1', 
    'G-B2-B6', 'G-B6-0'
]
anomaly_list_xd_full_gen = ['B1', 'B2', 'B4', 'B5', 'B6', 'G']
anomaly_list_msad = ['Assault', 'Explosion', 'Fighting', 'Fire', 'Object_falling', 'People_falling', 'Robbery', 'Shooting', 'Traffic_accident', 'Vandalism', 'Water_incident']


real_f_n = load_from_csv_by_label(real_csv, normal_list, 100)
real_f_a = load_from_csv_by_label(real_csv, anomaly_list_msad, 10)
gen_f_n = load_from_csv_by_label(genFromreal_csv_n, normal_list, 100, sigma_idx=id)
gen_f_a = load_from_csv_by_label(genFromreal_csv_a, anomaly_list_msad, 10, sigma_idx=id)
# real_f_n = load_from_csv_random(real_csv, 100, 'Normal')
# real_f_a = load_from_csv_random(real_csv, 100, 'Anomaly')
# gen_f_n = load_from_csv_random(genFromreal_csv_n, 100, 'Normal')
# gen_f_a = load_from_csv_random(genFromreal_csv_a, 100, 'Anomaly')
# gen_f_n = np.load('gen_normal_noisy_c0.npy')
# gen_f_a = np.load('gen_anomaly_noisy_c0.npy')

data_dict = {
    'Real normal': real_f_n,
    'Real anomaly': real_f_a,
    'Gen normal': gen_f_n,
    'Gen anomaly': gen_f_a
}

def preprocess_and_sample(data, max_samples=10000):
    if len(data.shape) == 3:
        data = data.reshape(-1, data.shape[-1])
    if data.shape[0] > max_samples:
        idx = np.random.choice(data.shape[0], max_samples, replace=False)
        data = data[idx]
    return data

processed_data = {k: preprocess_and_sample(v) for k, v in data_dict.items()}
keys = list(processed_data.keys())
combinations = list(itertools.combinations(keys, 2))
indices = {}
curr = 0
for key in keys:
    n = len(processed_data[key])
    indices[key] = (curr, curr + n)
    curr += n

# Concatenate all features
all_feats = []
all_labels = []

for key, feat in processed_data.items():
    all_feats.append(feat)
    all_labels.extend([key] * len(feat))

all_feats = np.concatenate(all_feats, axis=0)

# Optionally reduce dimensionality with PCA first (recommended)
if all_feats.shape[1] > 50:
    all_feats = PCA(n_components=50, random_state=42).fit_transform(all_feats)

# t-SNE
tsne = TSNE(
    n_components=2,
    init='pca',
    learning_rate='auto',
    random_state=42
)
all_embedded = tsne.fit_transform(all_feats)

# Colors and markers
color_map = {
    'Real normal': '#1f77b4',
    'Real anomaly': '#d62728',
    'Gen normal': '#2ca02c',
    'Gen anomaly': '#ff7f0e'
}

plt.figure(figsize=(8, 8))

start = 0
for key, feat in processed_data.items():
    n = len(feat)
    end = start + n
    plt.scatter(
        all_embedded[start:end, 0],
        all_embedded[start:end, 1],
        s=15,
        alpha=0.6,
        label=key,
        c=color_map[key]
    )
    start = end

plt.legend(fontsize=10)
plt.title("t-SNE Visualization of Real / Generated Features", fontsize=14)
plt.axis('off')
plt.tight_layout()
plt.savefig("tsne_all_features.png", dpi=300)

# 2. Plot the results and compute FID
fig, axes = plt.subplots(2, 3, figsize=(18, 12))
axes = axes.flatten()

for i, (key1, key2) in enumerate(combinations):
    ax = axes[i]
    
    # Reuse the precomputed t-SNE coordinates
    idx1_s, idx1_e = indices[key1]
    idx2_s, idx2_e = indices[key2]
    
    emb1 = all_embedded[idx1_s:idx1_e]
    emb2 = all_embedded[idx2_s:idx2_e]
    
    # Compute FID from the original features
    fid_score = calculate_fid(processed_data[key1], processed_data[key2])

    print(f'{key1} and {key2} fid:{fid_score}')
    
    # Plot the results
    ax.scatter(emb1[:, 0], emb1[:, 1], label=key1, alpha=0.5, s=10, c=color_map[key1])
    ax.scatter(emb2[:, 0], emb2[:, 1], label=key2, alpha=0.5, s=10, c=color_map[key2])
    
    ax.set_title(f"{key1} vs {key2}\nFID: {fid_score:.2f}")
    ax.legend()
    ax.axis('off')

plt.tight_layout()
plt.savefig('tsne_comparison.png', dpi=300)
# plt.show()


