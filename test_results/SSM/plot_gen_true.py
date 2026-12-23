import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import itertools
from scipy import linalg

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman"] + plt.rcParams["font.serif"]

def load_from_csv_random(csv_path, max_samples=1000, tag=None, sigma_idx=None):
    if not os.path.exists(csv_path):
        print(f"Error: CSV path {csv_path} does not exist.")
        return np.array([])

    df = pd.read_csv(csv_path)

    if tag == 'Normal':
        df = df[df['label'] == 'Normal']
    elif tag == 'Anomaly':
        df = df[df['label'] != 'Normal']
    
    if sigma_idx is not None:
        if 'sigma_idx' in df.columns:
            df = df[df['sigma_idx'] == sigma_idx]
        else:
            print(f"Warning: 'sigma_idx' column not found in {csv_path}")

    if df.empty:
        print(f"Warning: No data found for tag='{tag}' and sigma_idx={sigma_idx}")
        return np.array([])

    num_to_sample = min(len(df), max_samples)
    sampled_df = df.sample(n=num_to_sample, random_state=42)
    
    all_features = []
    for _, row in sampled_df.iterrows():
        file_path = row['path']
        if os.path.exists(file_path):
            try:
                data = np.load(file_path)
                all_features.append(data.reshape(-1, 512))
            except Exception as e:
                print(f"Error loading {file_path}: {e}")
        else:
            print(f"File missing: {file_path}")
            
    if all_features:
        return np.concatenate(all_features, axis=0)
    else:
        return np.array([])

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

np.random.seed(42)

real_csv = 'list/UCF/ucf_CLIP_rgb.csv'

genFromreal_csv = f'list/UCF/ucf_CLIP_generated_samples_real_combine.csv'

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

id = 9
real_f_n = load_from_csv_random(real_csv, tag='Normal', max_samples=400)
real_f_a = load_from_csv_random(real_csv, tag='Anomaly', max_samples=400)
gen_f_n = load_from_csv_random(genFromreal_csv, tag='Normal', max_samples=400, sigma_idx=id)
gen_f_a = load_from_csv_random(genFromreal_csv, tag='Anomaly', max_samples=400, sigma_idx=id)

data_dict = {
    'Real Normal': real_f_n,
    'Real Anomaly': real_f_a,
    'Gen Normal': gen_f_n,
    'Gen Anomaly': gen_f_a
}

def preprocess_and_sample(data, max_samples=10000):
    if len(data.shape) == 3:
        data = data.reshape(-1, data.shape[-1])
    if data.shape[0] > max_samples:
        idx = np.random.choice(data.shape[0], max_samples, replace=False)
        data = data[idx]
    return data

# Preprocess and subsample
processed_data = {k: preprocess_and_sample(v, max_samples=30000) for k, v in data_dict.items() if v.size > 0}

# Record the start and end offsets of each group in the combined array
keys = list(processed_data.keys())
all_feats = []
indices = {}
curr = 0
for key in keys:
    feat = processed_data[key]
    all_feats.append(feat)
    n = len(feat)
    indices[key] = (curr, curr + n)
    curr += n

all_feats = np.concatenate(all_feats, axis=0)

# --- 4. Reduce dimensionality ---
print(f"Running DR on {all_feats.shape[0]} samples...")
# Apply PCA first to speed up t-SNE
if all_feats.shape[1] > 50:
    all_feats = PCA(n_components=50, random_state=42).fit_transform(all_feats)

tsne = TSNE(n_components=2, init='pca', learning_rate='auto', random_state=42)
all_embedded = tsne.fit_transform(all_feats)

# --- 5. Plot the results ---
color_map = {
    'Real Normal': '#1f77b4',   # Blue
    'Real Anomaly': '#d62728',  # Red
    'Gen Normal': '#2ca02c',    # Green
    'Gen Anomaly': '#ff7f0e'    # Orange
}

# Define the four comparisons
selected_combinations = [
    ('Real Normal', 'Real Anomaly'), # Class separation in real data
    ('Real Normal', 'Gen Normal'),   # Alignment of normal distributions
    ('Real Anomaly', 'Gen Anomaly'),  # Alignment of anomaly distributions
    ('Gen Normal', 'Gen Anomaly')   # Class separation in generated data
]

fig, axes = plt.subplots(1, 4, figsize=(14, 2))
axes = axes.flatten()

for i, (key1, key2) in enumerate(selected_combinations):
    ax = axes[i]
    
    # Select the corresponding t-SNE coordinates
    s1, e1 = indices[key1]
    s2, e2 = indices[key2]
    emb1 = all_embedded[s1:e1]
    emb2 = all_embedded[s2:e2]
    
    # Draw the scatter plot
    ax.scatter(emb1[:, 0], emb1[:, 1], label=key1, alpha=0.6, s=12, c=color_map[key1])
    ax.scatter(emb2[:, 0], emb2[:, 1], label=key2, alpha=0.6, s=12, c=color_map[key2])
    
    # ax.set_title(f"Comparison: {key1} vs {key2}", fontsize=14, fontweight='bold')
    ax.legend(loc='upper right', frameon=True)
    ax.set_xticks([])
    ax.set_yticks([])
    # Add outlines
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color('#cccccc')

plt.tight_layout()

# Save
plt.savefig('tsne_comparison_final.pdf', format='pdf', bbox_inches='tight')
plt.savefig('tsne_comparison_final.png', dpi=300, bbox_inches='tight')
plt.savefig("tsne_comparison_final.svg", format='svg', bbox_inches='tight')
print("Done! Figures saved as PDF and PNG SVG.")
plt.show()