import math
import os
import sys
import time

from tqdm import tqdm

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

import numpy as np
import torch

from src.SSM_OOD.UCF import ucf_option
from src.SSM_OOD.pretrain_ncsn import option
from src.SSM_OOD.MOScoreNet import ScoreNet, ncsn_mlp, ncsn, ncsn_trans
from sklearn.manifold import TSNE

device = "npu:1" if torch.npu.is_available() else "cpu"
# max_n = torch.from_numpy(np.load('list/UCF/train_max_n.npy')).to(device)
# min_n = torch.from_numpy(np.load('list/UCF/train_min_n.npy')).to(device)
# max_a = torch.from_numpy(np.load('list/UCF/train_max_a.npy')).to(device)
# min_a = torch.from_numpy(np.load('list/UCF/train_min_a.npy')).to(device)

# real_f_n = torch.from_numpy(np.load('list/UCF/ucf_clip_features_normal.npy')).to(device)
# real_f_a = torch.from_numpy(np.load('list/UCF/ucf_clip_features_anomaly.npy')).to(device)

def anneal_langevin_dynamics(score_net,pts,sigmas,begin_sigma_idx,lr=0.1,n_steps_each=100):
    with torch.no_grad():
        for c, sigma in enumerate(sigmas[begin_sigma_idx:]):
            sigma_vec = torch.full((pts.shape[0],),float(sigma),device=pts.device,dtype=pts.dtype)
            # sigma_emb = score_net.sigma_emb(sigma_vec)

            current_lr = lr * (sigma / sigmas[-1]) ** 2

            for i in range(n_steps_each):
                grad = score_net(pts, sigma_vec)

                # Langevin update
                # grad = grad * -1
                noise = torch.randn_like(pts) * torch.sqrt(current_lr * 2) 
                pts = pts + current_lr * grad + noise

                if i % 10 == 0:
                    print(f'c:{c}, step size:{current_lr}, pts max:{pts.max():.8f}, pts min:{pts.min():.8f}, pts mean:{pts.mean():.8f}, pts std:{pts.std():.8f}, grad max:{grad.max():.8f}, grad min:{grad.min():.8f}, grad mean:{grad.mean():.8f}')

    return pts

def sample(B, T, D, begin_sigma_idx, tag, args, checkpoint_path):
    # model = ScoreNet(args.embed_dim, args.visual_length, args.visual_width, args.visual_head, 
    #                     args.visual_layers, args.attn_window, args.prompt_prefix, args.prompt_postfix, 
    #                     args.nums_anomaly, args.layer_ncsn, args.p_uncond, args.num_sigmas, args.ldSample_lr, 
    #                     args.n_steps_each, device, args.sigma_high, args.sigma_low, args.anneal_power, args.sm)
    model = ncsn_trans(args.visual_width, args.visual_length, args.layer_ncsn, args.head_ncsn, args.num_sigmas, device)
    model.to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'], strict=False)
    cls_list = [
    'Abuse', 'Arrest', 'Arson', 'Assault',
    'Burglary', 'Explosion', 'Fighting', 'RoadAccidents',
    'Robbery', 'Shooting', 'Shoplifting', 'Stealing', 'Vandalism'
    ]

    # text_uncond_cache = model.encode_textprompt([""])
    # text_n = model.encode_textprompt(['Normal'])
    # text_a = model.encode_textprompt(cls_list)

    # if cond_tag is False:
    #     text = text_uncond_cache
    # else:
    #     if tag == 'normal':
    #         text = text_n
    #     else:
    #         text = text_a

    mini_batch_size = 256
    num_batches = (B + mini_batch_size - 1) // mini_batch_size
    all_samples = []

    mu = 0.002
    beta = 0.1
    sigmas = torch.from_numpy(np.exp(np.linspace(np.log(args.sigma_high), np.log(args.sigma_low), args.num_sigmas))).float().to(device)

    right_bound = 11
    left_bound = -4

    for i in tqdm(range(num_batches)):
        if tag == 'normal':
            current_batch_size = real_f_n.shape[0]
            current_samples = real_f_n + torch.randn_like(real_f_n).to(device) * sigmas[begin_sigma_idx]
        elif tag == 'anomaly':
            current_batch_size = real_f_a.shape[0]
            current_samples = real_f_a + torch.randn_like(real_f_a).to(device) * sigmas[begin_sigma_idx]
        else:
            current_batch_size = min(mini_batch_size, B - i * mini_batch_size)
            current_samples = torch.randn(current_batch_size, T, D).to(device)
        # repeats = math.ceil(current_batch_size / text.shape[0])
        # text = text.repeat(repeats, 1)[:current_batch_size]
        lengths = torch.full((current_samples.shape[0],), current_samples.shape[1]).to(device)
        # current_samples = torch.normal(0, 0.01, size=(current_batch_size, T, D)).to(device)
        # current_samples = mu + beta*(current_samples - mu)
        current_samples = anneal_langevin_dynamics(model,current_samples,sigmas,begin_sigma_idx,lr=args.ldSample_lr,n_steps_each=args.n_steps_each)
        # current_samples = torch.clamp(current_samples, -5, 12)
        all_samples.append(current_samples.cpu())

    samples = torch.cat(all_samples, dim=0)

    print(f"采样完成，最终样本形状: {samples.shape}")
    
    return samples


if __name__ == '__main__':
    args = option.parser.parse_args()

    label_map = dict({'Normal': 'Normal', 'Abuse': 'Abuse', 'Arrest': 'Arrest', 'Arson': 'Arson', 'Assault': 'Assault', 'Burglary': 'Burglary', 'Explosion': 'Explosion', 'Fighting': 'Fighting', 'RoadAccidents': 'RoadAccidents', 'Robbery': 'Robbery', 'Shooting': 'Shooting', 'Shoplifting': 'Shoplifting', 'Stealing': 'Stealing', 'Vandalism': 'Vandalism'})

    B = 256
    tag = 'anomaly_noisy'
    begin_sigma_idx = 0
    # checkpoint_path = 'save_checkpoints/NCSN-pretrain-XD-2026-01-13-02-43-03/checkpoint.pth'
    # checkpoint_path = r'save_checkpoints/NCSN-pretrain-2026-01-16-02-34-54/checkpoint_anomaly.pth'  # xd
    # checkpoint_path = r'save_checkpoints/NCSN-pretrain-2026-01-15-02-17-25/checkpoint_anomaly.pth'  # ucf full

    checkpoint_path = 'model/NCSN_pretrain/ucf/checkpoint_anomaly.pth'
    # checkpoint_path = 'model/NCSN_pretrain/msad/checkpoint_normal_msad.pth'

    begin_time = time.time()
    samples = sample(B, args.visual_length, args.visual_width, begin_sigma_idx, tag, args, checkpoint_path)
    print(time.time()-begin_time)

    # for i, pts in enumerate(all_pts):
    #     np.save(f'samples_test/gen_Anomaly_real_{i}.npy', pts.detach().cpu().numpy())

    # np.save(f'gen_{tag}_c0.npy', samples.numpy())
    # np.save(f'gen_{tag}_real_c{begin_sigma_idx}_sample_c{begin_sigma_idx}.npy', samples.numpy())
