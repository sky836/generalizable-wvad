import os
import sys

import numpy as np

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

import numpy as np
import torch

import torch.nn.functional as F
from scipy.linalg import sqrtm

from sample_test import sample
from utils.dataset import UCFDataset
from torch.utils.data import DataLoader
from src.SSM_OOD.UCF import ucf_option


def calculate_clip_fid(real_features, gen_features):
    mu1 = np.mean(real_features, axis=0)
    sigma1 = np.cov(real_features, rowvar=False)
    
    mu2 = np.mean(gen_features, axis=0)
    sigma2 = np.cov(gen_features, rowvar=False)

    ssdiff = np.sum((mu1 - mu2)**2)

    covmean = sqrtm(sigma1.dot(sigma2))
    
    if np.iscomplexobj(covmean):
        covmean = covmean.real
        
    trace_term = np.trace(sigma1 + sigma2 - 2 * covmean)
    
    fid_score = ssdiff + trace_term
    
    return fid_score


def cosine_similarity(real, gen, sample_size=2000):
    """
    Sample real and generated features for pairwise cosine similarity without building the full N x N matrix.
    """
    # sample
    idx_r = torch.randperm(real.size(0))[:sample_size]
    idx_g = torch.randperm(gen.size(0))[:sample_size]

    real_s = F.normalize(real[idx_r], dim=-1)
    gen_s = F.normalize(gen[idx_g], dim=-1)

    # pairwise (sample_size,)
    cos = (real_s * gen_s).sum(dim=-1)

    return cos


args = ucf_option.parser.parse_args()
label_map = dict({'Normal': 'normal', 'Abuse': 'abuse', 'Arrest': 'arrest', 'Arson': 'arson',
                  'Assault': 'assault', 'Burglary': 'burglary', 'Explosion': 'explosion',
                  'Fighting': 'fighting', 'RoadAccidents': 'roadAccidents', 'Robbery': 'robbery',
                  'Shooting': 'shooting', 'Shoplifting': 'shoplifting', 'Stealing': 'stealing',
                  'Vandalism': 'vandalism'})

normal_dataset = UCFDataset(args.visual_length, args.train_list, False, label_map, True)
normal_loader = DataLoader(normal_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)

B = 10
samples = sample(B, args.visual_length, args.visual_width, 'Normal', args)

# collect real features
true_features_N = []
for i, data in enumerate(normal_loader):
    if i == B:
        break
    f = data[0]
    true_features_N.append(f.cpu())
true_features_N = torch.cat(true_features_N, dim=0)

true_features_N_np = true_features_N.numpy().reshape(-1, args.visual_width)

# samples = torch.rand(B, 256, 512).reshape(-1, args.visual_width)
samples = samples.numpy().reshape(-1, args.visual_width)

# =============== Added Cosine Similarity Checking ===============

real = torch.tensor(true_features_N_np, dtype=torch.float32)
gen = torch.tensor(samples, dtype=torch.float32)

# (1) Real-Gen cosine
n = 2000
cos_pair = cosine_similarity(real, gen, sample_size=n)
print(f"Real-Gen Pairwise Cosine: mean={cos_pair.mean().item():.4f}, "
      f"median={cos_pair.median().item():.4f}")

# (2) Real-Real cosine
cos_real = cosine_similarity(real, real, sample_size=n)
print(f"Real-Real Cosine: mean={cos_real.mean().item():.4f}, "
      f"median={cos_real.median().item():.4f}")

# (3) Gen-Gen cosine
cos_gen = cosine_similarity(gen, gen, sample_size=n)
print(f"Gen-Gen Cosine:  mean={cos_gen.mean().item():.4f}, "
      f"median={cos_gen.median().item():.4f}")

# ================================================================

# compute fid
# samples = torch.randn(B, 256, 512).reshape(-1, args.visual_width).numpy()
fid_score = calculate_clip_fid(true_features_N_np, samples)
print(f"\nFID Score: {fid_score:.4f}")


# Measure similarity to text
AnomalyTextFeat = torch.load('list/Anomaly_text_features.pt', map_location=gen.device)
text_feat = AnomalyTextFeat.float()

# Normalize
text_norm = F.normalize(text_feat, dim=-1)

# Normalize real and generated features
real_norm = F.normalize(real, dim=-1)
gen_norm  = F.normalize(gen, dim=-1)

cos_real_text = real_norm @ text_norm.t()
cos_gen_text = gen_norm @ text_norm.t()

print(f"Real-Text Cosine:  mean={cos_real_text.mean().item():.4f}, "
      f"median={cos_real_text.median().item():.4f}, "
      f"max={cos_real_text.max().item():.4f}")

print(f"Gen-Text Cosine:   mean={cos_gen_text.mean().item():.4f}, "
      f"median={cos_gen_text.median().item():.4f}, "
      f"max={cos_gen_text.max().item():.4f}")

