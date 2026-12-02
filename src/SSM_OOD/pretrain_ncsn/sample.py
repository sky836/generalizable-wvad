import os
import sys
import time

import pandas as pd
from tqdm import tqdm

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

import numpy as np
import torch
# import torch_npu
from torch.utils.data import DataLoader
from pretrain_ncsn import option
from MOScoreNet import ScoreNet, ncsn_mlp, ncsn, ncsn_trans
from sklearn.manifold import TSNE
from utils.dataset import MsadDataset, UCFDataset, UCFDataset_read, XDDataset_read

device = "npu:0" if torch.npu.is_available() else "cpu"

# real_path = 'list/UCF/ucf_CLIP_rgb.csv'
real_path_ovd = 'list/XD/xd_CLIP_rgb_OVD.csv'

def anneal_langevin_dynamics(score_net,pts,sigmas,begin_sigma_idx,lr=0.1,n_steps_each=100):
    with torch.no_grad():
        for c, sigma in enumerate(sigmas[begin_sigma_idx:]):
            sigma_vec = torch.full((pts.shape[0],),float(sigma),device=pts.device,dtype=pts.dtype)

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

def sample_from_real(begin_sigma_idx, args, tag, model, loader):
    sigmas = torch.from_numpy(np.exp(np.linspace(np.log(args.sigma_high), np.log(args.sigma_low), args.num_sigmas))).float().to(device)

    old_root = "ucf/UCFClipFeatures"
    new_root = f"ucf/Anomaly_samples_ovd9/sample_real_{begin_sigma_idx}"
    results = [] 

    for i, item in enumerate(loader):
        old_path = item[-1][0]
        label = item[1][0]
        real_f = item[0].to(device)
        length = item[2]

        # current_sigma_idx = (i+begin_sigma_idx) % args.num_sigmas
        current_sigma_idx = begin_sigma_idx
        
        path_sample = old_path.replace(old_root, new_root)
        os.makedirs(os.path.dirname(path_sample), exist_ok=True)

        samples = real_f + torch.randn_like(real_f).to(device) * sigmas[current_sigma_idx]
        samples = anneal_langevin_dynamics(model, samples, sigmas, current_sigma_idx, 
                                           lr=args.ldSample_lr, n_steps_each=args.n_steps_each)
        
        samples = samples.reshape(samples.shape[0]*samples.shape[1], samples.shape[2])
        samples = samples[:length]

        # np.save(path_sample, samples.detach().cpu().numpy())
        results.append({'path': path_sample, 'label': label})
        
        if i % 100 == 0:
            print(f"Processed: {path_sample}")
    
    # df_generated = pd.DataFrame(results)
    # df_generated.to_csv(f'list/UCF/sample_ovd9_list/ucf_CLIP_generated_samples_{tag}_real_{begin_sigma_idx}_ovd9.csv', index=False)
    # df_generated.to_csv(f'list/MSAD/msad_CLIP_generated_samples_{tag}_real_{begin_sigma_idx}.csv', index=False)
    
    return results


def sample_from_noisy(B, T, D, begin_sigma_idx, tag, args, model):
    sigmas = torch.from_numpy(np.exp(np.linspace(np.log(args.sigma_high), np.log(args.sigma_low), args.num_sigmas))).float().to(device)
    save_path = '/home/ma-user/work/datasets/xd/Anomaly_samples_ovd1/sample_noisy'
    os.makedirs(save_path, exist_ok=True)

    mini_batch_size = 1
    num_batches = (B + mini_batch_size - 1) // mini_batch_size

    results = []
    
    for i in tqdm(range(num_batches)):
        current_batch_size = min(mini_batch_size, B - i * mini_batch_size)
        current_samples = torch.randn(current_batch_size, T, D).to(device) 

        current_samples = anneal_langevin_dynamics(model,current_samples,sigmas,begin_sigma_idx,lr=args.ldSample_lr,n_steps_each=args.n_steps_each)
        file_name = f"sample_{tag}_{i}.npy"
        path_sample = os.path.join(save_path, file_name)
        np.save(path_sample, current_samples.detach().cpu().numpy())

        results.append({'path': path_sample, 'label': tag})

        if i % 100 == 0:
            print(f"Processed: {path_sample}")
    
    df_generated = pd.DataFrame(results)
    df_generated.to_csv(f'list/XD/sample_ovd1_list/xd_CLIP_generated_samples_{tag}_noisy.csv', index=False)
    
    return results


if __name__ == '__main__':
    args = option.parser.parse_args()

    label_map = dict({'A': 'normal', 'B1': 'fighting', 'B2': 'shooting', 'B4': 'riot', 'B5': 'abuse', 'B6': 'car accident', 'G': 'explosion'})
    label2id = {name: idx for idx, name in enumerate(k for k in label_map.keys() if k != 'A')}

    B_a = 3750
    B_n = 3600
    T = 256
    D = 512

    # checkpoint_path_anomaly = 'model/NCSN_pretrain/ucf/checkpoint_anomaly_ucfFull.pth'
    checkpoint_path_normal = 'model/NCSN_pretrain/ucf/checkpoint_normal.pth'
    
    model_normal = ncsn_trans(args.visual_width, args.visual_length, args.layer_ncsn, args.head_ncsn, args.num_sigmas, device)
    model_normal.to(device)
    checkpoint_normal = torch.load(checkpoint_path_normal, map_location=device)
    model_normal.load_state_dict(checkpoint_normal['model_state_dict'], strict=True)

    # model_anomaly = ncsn_trans(args.visual_width, args.visual_length, args.layer_ncsn, args.head_ncsn, args.num_sigmas, device)
    # model_anomaly.to(device)
    # checkpoint_anomaly = torch.load(checkpoint_path_anomaly, map_location=device)
    # model_anomaly.load_state_dict(checkpoint_anomaly['model_state_dict'], strict=True)

    # begin_time = time.time()
    # # sample_from_noisy(B_n, T, D, 0, 'normal', args, model_normal)
    # sample_from_noisy(B_a, T, D, 0, 'anomaly', args, model_anomaly)
    # print(time.time()-begin_time)

    normal_dataset = UCFDataset_read(args.visual_length, args.train_list_ucf, False, True)
    normal_loader = DataLoader(normal_dataset, batch_size=1, shuffle=False, drop_last=False)
    # anomaly_dataset = UCFDataset(args.visual_length, args.train_list_ucf, False, False)
    # anomaly_loader = DataLoader(anomaly_dataset, batch_size=1, shuffle=False, drop_last=False)

    # normal_dataset = XDDataset_read(args.visual_length, args.train_list_xd, False, label_map, True)
    # normal_loader = DataLoader(normal_dataset, batch_size=1, shuffle=True, drop_last=True)
    # anomaly_dataset = XDDataset_read(args.visual_length, args.train_list_xd, False, label_map, False)
    # anomaly_loader = DataLoader(anomaly_dataset, batch_size=1, shuffle=False, drop_last=False)

    # anomaly_dataset = MsadDataset(args.visual_length, args.train_list_msad, False, False)
    # anomaly_loader = DataLoader(anomaly_dataset, batch_size=1, shuffle=False, drop_last=False)

    begin_time = time.time()
    # sample_from_real(0, args, 'anomaly', model_anomaly, anomaly_loader)
    sample_from_real(0, args, 'normal', model_normal, normal_loader)
    # for i in range(1, args.num_sigmas):
    #     sample_from_real(i, args, 'normal', model_normal, normal_loader)
    #     sample_from_real(i, args, 'anomaly', model_anomaly, anomaly_loader)
    print(time.time()-begin_time)

    # begin_time = time.time()
    # for i in range(2):
    #     # sample_from_real(i, args, 'normal', model_normal, normal_loader)
    #     sample_from_real(i, args, 'anomaly', model_anomaly, anomaly_loader)
    # print(time.time()-begin_time)
    
