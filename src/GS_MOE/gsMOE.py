import os
import sys

import numpy as np

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

import math
from einops import rearrange
import torch
import torch_npu

import torch
import torch.nn as nn
from torch.nn.modules.module import Module
import torch
import torch.nn.functional as F

from utils.tools import gaussian_kernel_mining, temporal_gaussian_splatting

def norm(data):
    l2 = torch.norm(data, p = 2, dim = -1, keepdim = True)
    return torch.div(data, l2)

class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn
    def forward(self, x, **kwargs):
        return self.fn(self.norm(x), **kwargs)

class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout = 0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )
    def forward(self, x):
        return self.net(x)

class Attention(nn.Module):
    def __init__(self, dim, heads = 8, dim_head = 64, dropout = 0.):
        super().__init__()
        inner_dim = dim_head *  heads
        project_out = not (heads == 1 and dim_head == dim)

        self.heads = heads
        self.scale = dim_head ** -0.5

        self.attend = nn.Softmax(dim = -1)
        self.to_qkv = nn.Linear(dim, inner_dim * 4, bias = False)

        self.to_out = nn.Sequential(
            nn.Linear(2*inner_dim, dim),
            nn.Dropout(dropout)
        ) if project_out else nn.Identity()

    def forward(self, x):
        b,n,d=x.size()
        qkvt = self.to_qkv(x).chunk(4, dim = -1)   
        q, k, v, t = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h = self.heads), qkvt)

        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale

        attn1 = self.attend(dots)

        tmp_ones = torch.ones(n).to(x.device)
        tmp_n = torch.linspace(1, n, n).to(x.device)
        tg_tmp = torch.abs(tmp_n * tmp_ones - tmp_n.view(-1,1))
        attn2 = torch.exp(-tg_tmp / torch.exp(torch.tensor(1.)))
        attn2 = (attn2 / attn2.sum(-1)).unsqueeze(0).unsqueeze(1).repeat(b,self.heads, 1, 1)

        out = torch.cat([torch.matmul(attn1, v),torch.matmul(attn2, t)],dim=-1)
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)


class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout = 0.):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                PreNorm(dim, Attention(dim, heads = heads, dim_head = dim_head, dropout = dropout)),
                PreNorm(dim, FeedForward(dim, mlp_dim, dropout = dropout))
            ]))
    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return x

class Memory_Unit(Module):
    def __init__(self, nums, dim):
        super().__init__()
        self.dim = dim
        self.nums = nums
        self.memory_block = nn.Parameter(torch.empty(nums, dim))
        self.sig = nn.Sigmoid()
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.memory_block.size(1))
        self.memory_block.data.uniform_(-stdv, stdv)
        if self.memory_block is not None:
            self.memory_block.data.uniform_(-stdv, stdv)
    
       
    def forward(self, data):  ####data size---> B,T,D       K,V size--->K,D
        attention = self.sig(torch.einsum('btd,kd->btk', data, self.memory_block) / (self.dim**0.5))   #### Att---> B,T,K
        temporal_att = torch.topk(attention, self.nums//16+1, dim = -1)[0].mean(-1)
        augment = torch.einsum('btk,kd->btd', attention, self.memory_block)                   #### feature_aug B,T,D
        return temporal_att, augment

class Temporal(Module):
    def __init__(self, input_size, out_size):
        super(Temporal, self).__init__()
        self.conv_1 = nn.Sequential(
            nn.Conv1d(in_channels=input_size, out_channels=out_size, kernel_size=3,
                    stride=1, padding=1),
            nn.ReLU(),
        )
    def forward(self, x):  
        x = x.permute(0, 2, 1)
        x = self.conv_1(x)
        x = x.permute(0, 2, 1)
        return x

class ADCLS_head(Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(in_dim,128), nn.ReLU(), nn.Linear(128,out_dim), nn.Sigmoid())
    def forward(self, x):
        return self.mlp(x)

class URDMU(Module):
    def __init__(self, input_size, flag, a_nums, n_nums):
        super().__init__()
        self.flag = flag
        self.a_nums = a_nums
        self.n_nums = n_nums

        self.embedding = Temporal(input_size,512)
        self.triplet = nn.TripletMarginLoss(margin=1)
        self.cls_head = ADCLS_head(1024, 1)
        self.Amemory = Memory_Unit(nums=a_nums, dim=512)
        self.Nmemory = Memory_Unit(nums=n_nums, dim=512)
        self.selfatt = Transformer(512, 2, 4, 128, 512, dropout = 0.5)
        self.encoder_mu = nn.Sequential(nn.Linear(512, 512))
        self.encoder_var = nn.Sequential(nn.Linear(512, 512))
        self.relu = nn.ReLU()
    def _reparameterize(self, mu, logvar):
        std = torch.exp(logvar).sqrt()
        epsilon = torch.randn_like(std)
        return mu + epsilon * std

    def latent_loss(self, mu, var):
        kl_loss = torch.mean(-0.5 * torch.sum(1 + var - mu ** 2 - var.exp(), dim = 1))
        return kl_loss

    def forward(self, x):
        if len(x.size()) == 4:
            b, n, t, d = x.size()
            x = x.reshape(b * n, t, d)
        else:
            b, t, d = x.size()
            n = 1
        x = self.embedding(x)
        x = self.selfatt(x)
        if self.flag == "Train":
            N_x = x[:b*n//2]                  #### Normal part
            A_x = x[b*n//2:]                  #### Abnormal part
            A_att, A_aug = self.Amemory(A_x)   ###bt,btd,   anomaly video --->>>>> Anomaly memeory  at least 1 [1,0,0,...,1]
            N_Aatt, N_Aaug = self.Nmemory(A_x) ###bt,btd,   anomaly video --->>>>> Normal memeory   at least 0 [0,1,1,...,1]

            A_Natt, A_Naug = self.Amemory(N_x) ###bt,btd,   normal video --->>>>> Anomaly memeory   all 0 [0,0,0,0,0,...,0]
            N_att, N_aug = self.Nmemory(N_x)   ###bt,btd,   normal video --->>>>> Normal memeory    all 1 [1,1,1,1,1,...,1]
    
            _, A_index = torch.topk(A_att, t//16 + 1, dim=-1)
            negative_ax = torch.gather(A_x, 1, A_index.unsqueeze(2).expand([-1, -1, x.size(-1)])).mean(1).reshape(b//2,n,-1).mean(1)
            
            _, N_index = torch.topk(N_att, t//16 + 1, dim=-1)
            anchor_nx=torch.gather(N_x, 1, N_index.unsqueeze(2).expand([-1, -1, x.size(-1)])).mean(1).reshape(b//2,n,-1).mean(1)

            _, P_index = torch.topk(N_Aatt, t//16 + 1, dim=-1)
            positivte_nx = torch.gather(A_x, 1, P_index.unsqueeze(2).expand([-1, -1, x.size(-1)])).mean(1).reshape(b//2,n,-1).mean(1)
               
            triplet_margin_loss = self.triplet(norm(anchor_nx), norm(positivte_nx), norm(negative_ax))

            N_aug_mu = self.encoder_mu(N_aug)
            N_aug_var = self.encoder_var(N_aug)
            N_aug_new = self._reparameterize(N_aug_mu, N_aug_var)
            
            anchor_nx_new = torch.gather(N_aug_new, 1, N_index.unsqueeze(2).expand([-1, -1, x.size(-1)])).mean(1).reshape(b//2,n,-1).mean(1)

            A_aug_new = self.encoder_mu(A_aug)
            negative_ax_new = torch.gather(A_aug_new, 1, A_index.unsqueeze(2).expand([-1, -1, x.size(-1)])).mean(1).reshape(b//2,n,-1).mean(1)
            
            kl_loss = self.latent_loss(N_aug_mu, N_aug_var)

            A_Naug = self.encoder_mu(A_Naug)
            N_Aaug = self.encoder_mu(N_Aaug)
          
            distance = torch.relu(100 - torch.norm(negative_ax_new, p=2, dim=-1) + torch.norm(anchor_nx_new, p=2, dim=-1)).mean()
            x = torch.cat((x, (torch.cat([N_aug_new + A_Naug, A_aug_new + N_Aaug], dim=0))), dim=-1)
            pre_att = self.cls_head(x).reshape((b, n, -1)).mean(1)
    
            return {
                    "frame": pre_att,
                    'triplet_margin': triplet_margin_loss,
                    'kl_loss': kl_loss, 
                    'distance': distance,
                    'A_att': A_att.reshape((b//2, n, -1)).mean(1),
                    "N_att": N_att.reshape((b//2, n, -1)).mean(1),
                    "A_Natt": A_Natt.reshape((b//2, n, -1)).mean(1),
                    "N_Aatt": N_Aatt.reshape((b//2, n, -1)).mean(1)
                }
        else:           
            _, A_aug = self.Amemory(x)
            _, N_aug = self.Nmemory(x)  

            A_aug = self.encoder_mu(A_aug)
            N_aug = self.encoder_mu(N_aug)

            x = torch.cat([x, A_aug + N_aug], dim=-1)
           
            pre_att = self.cls_head(x).reshape((b, n, -1)).mean(1)
            return x, pre_att
    
class Expert(Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.selfatt = Transformer(dim, 2, 4, dim//2, dim, dropout = 0.5)
        self.fc1 = nn.Sequential(nn.Linear(dim, dim//2), nn.ReLU(), nn.Linear(dim//2, dim))
        self.fc2 = nn.Sequential(nn.Linear(dim, 256), nn.GELU(), nn.Linear(256, 128), nn.GELU(), 
                      nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 1), nn.Sigmoid())
    
    def forward(self, x):
        res = x
        x_self = self.selfatt(x)
        x = self.norm(res + x_self)
        x = self.fc1(x) + x_self    
        x = self.fc2(x)

        return x

class Gate(Module):
    def __init__(self, num_expert, dim):
        super().__init__()
        self.ScoreRefinement = nn.Linear(num_expert, dim)
        self.cross_attn1 = nn.MultiheadAttention(embed_dim=dim, num_heads=4, batch_first=True)
        self.cross_attn2 = nn.MultiheadAttention(embed_dim=dim, num_heads=4, batch_first=True)
        self.selfatt = Transformer(dim*2, 2, 4, dim*2//4, dim*2, dropout = 0.5)
        self.fc3 = nn.Sequential(nn.Linear(dim*2, 256), nn.GELU(), nn.Linear(256, 128), nn.GELU(), 
                      nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 1), nn.Sigmoid())
    
    def forward(self, x, f_urdmu):
        x = self.ScoreRefinement(x)
        first, _ = self.cross_attn1(x, f_urdmu, f_urdmu)
        second, _ = self.cross_attn2(f_urdmu, x, x)
        out = torch.cat([first, second], dim=-1)
        out = self.selfatt(out)
        out = self.fc3(out)
        return out

def detect_peaks(scores, prominence_threshold=0.2):
    B, T = scores.shape
    if T < 3:
        return [[] for _ in range(B)]
    
    device = scores.device
    dtype = scores.dtype
    peak_mask = torch.zeros(B, T, dtype=torch.bool, device=device)
    
    for i in range(1, T - 1):
        # Check for local maxima
        is_local_max_i = (scores[:, i] > scores[:, i - 1]) & (scores[:, i] > scores[:, i + 1])
        
        # Maximum of the previous two values
        start_prev = max(0, i - 2)
        prev_scores = scores[:, start_prev:i]
        max_prev = torch.max(prev_scores, dim=1)[0]
        
        # Maximum of the next two values
        end_next = min(T, i + 3)
        next_scores = scores[:, i + 1:end_next]
        max_next = torch.max(next_scores, dim=1)[0]
        
        # Use the larger of the two maxima as the local baseline
        local_floor = torch.max(max_prev, max_next)
        
        # Peak prominence
        prominence_i = scores[:, i] - local_floor
        
        # Peak criteria
        is_peak_i = is_local_max_i & (prominence_i > prominence_threshold)
        
        # Set the mask
        peak_mask[:, i][is_peak_i] = True
    
    # Extract peak indices for each batch
    peaks = [torch.nonzero(peak_mask[b]).squeeze(-1).tolist() for b in range(B)]
    return peaks

def generate_gaussian_kernels(scores, peaks, sigma_factor=1.0):
    """
    Generate Gaussian kernels based on detected peaks, supporting batch tensor input.
    
    Args:
    - scores: torch.Tensor, shape [B, T], anomaly scores (sigmoid applied).
    - peaks: list of lists, peaks[b] = list of peak indices for batch b.
    - sigma_factor: float, scaling factor for sigma.
    
    Returns:
    - kernels: list of tensors, kernels[b] = [K_b, T] Gaussian kernels for batch b.
    """
    B, T = scores.shape
    device = scores.device
    dtype = scores.dtype
    
    kernels_list = []
    for b in range(B):
        s_b = scores[b]  # [T] for this batch
        pks = peaks[b]   # list of peaks for this batch
        K = len(pks)
        if K == 0:
            kernels_list.append(torch.zeros(0, T, device=device, dtype=dtype))
            continue
        
        # Initialize Gi [K, T]
        Gi = torch.zeros(K, T, device=device, dtype=dtype)
        
        for idx, p in enumerate(pks):
            # Compute width Wi: min(v1, v2) - monotonic increase/decrease counts
            # v1: count preceding increasing (s[t] < s[t+1] from p-1 backward)
            v1 = 0
            for i in range(p-1, -1, -1):
                if s_b[i] < s_b[i+1]:
                    v1 += 1
                else:
                    break
            # v2: count following decreasing (s[t] < s[t-1] from p+1 forward)
            v2 = 0
            for i in range(p+1, T):
                if s_b[i] < s_b[i-1]:
                    v2 += 1
                else:
                    break
            width = min(v1, v2)
            
            # Window around peak
            start = max(0, p - width)
            end = min(T, p + width + 1)
            scores_window = s_b[start:end]
            sigma_i = sigma_factor * torch.std(scores_window) if len(scores_window) > 1 else sigma_factor * 1.0
            
            # Set Gi,t = 1 for t=p and for t in window where s[t] >= s[p] - sigma_i
            Gi[idx, p] = 1.0
            mask_high = (s_b[start:end] >= s_b[p] - sigma_i)
            Gi[idx, start:end][mask_high] = 1.0
        
        # Apply Gaussian splatting: fi(t) = Gi,t * exp(- (t - p)^2 / (2 sigma_i^2)) for each peak
        # Vectorized over t and idx
        gaussian_kernels = torch.zeros(K, T, device=device, dtype=dtype)
        for idx, p in enumerate(pks):
            # Recompute sigma_i for this peak (as in loop)
            v1, v2 = 0, 0
            for i in range(p-1, -1, -1):
                if s_b[i] < s_b[i+1]: v1 += 1
                else: break
            for i in range(p+1, T):
                if s_b[i] < s_b[i-1]: v2 += 1
                else: break
            width = min(v1, v2)
            start = max(0, p - width)
            end = min(T, p + width + 1)
            scores_window = s_b[start:end]
            sigma_i = sigma_factor * torch.std(scores_window) if len(scores_window) > 1 else sigma_factor * 1.0
            
            # Broadcast: t - p over T
            t = torch.arange(T, device=device, dtype=dtype).unsqueeze(0)  # [1, T]
            dist_sq = (t - p) ** 2  # [1, T]
            gauss = torch.exp(-dist_sq / (2 * sigma_i ** 2))  # [1, T]
            
            # fi = Gi[idx] * gauss.squeeze(0)  # [T]
            gaussian_kernels[idx] = Gi[idx] * gauss.squeeze(0)
        
        kernels_list.append(gaussian_kernels)
    
    return kernels_list

def compute_y_hat(kernels_list):
    """
    Compute pseudo-labels y_hat for a batch of videos from list of Gaussian kernels.
    
    Args:
    - kernels_list: list of tensors, where kernels_list[b] is shape [K_b, T] for batch b.
                   K_b = number of peaks for video b, T = temporal length.
    
    Returns:
    - y_hat: torch.Tensor, shape [B, T], normalized [0,1] pseudo-labels for all batches.
    """
    B = len(kernels_list)
    if B == 0:
        return torch.empty(0, 0)
    
    # Find max T across batches (assume all same T)
    T = kernels_list[0].shape[1] if B > 0 else 0
    device = kernels_list[0].device if B > 0 else torch.device('cpu')
    dtype = kernels_list[0].dtype if B > 0 else torch.float32
    
    y_hats = []
    for b in range(B):
        kernels = kernels_list[b]  # [K_b, T]
        K_b = kernels.shape[0]
        
        if K_b == 0:
            y_hats.append(torch.zeros(T, device=device, dtype=dtype))
            continue
        
        # Sum over peaks: sum f_i(t) for each t (Eq. 5, without || yet)
        sum_fi = torch.sum(kernels, dim=0)  # [T], non-negative
        
        # || sum_fi ||: absolute value (since >=0, redundant but matches paper)
        y_hat_b = torch.abs(sum_fi)  # [T]
        
        # Normalize to [0,1] to represent severity (paper: "target abnormal score between 0 and 1")
        max_val = y_hat_b.max()
        if max_val > 0:
            y_hat_b = y_hat_b / max_val
        
        y_hat_b = y_hat_b.clamp(0, 1)  # Ensure [0,1]
        y_hats.append(y_hat_b)
    
    # Stack to [B, T]
    y_hat = torch.stack(y_hats, dim=0)  # [B, T]
    return y_hat

def tgs_loss(abnormal_scores, normal_scores, y_hat, lambda_norm=1.0):
    """Compute TGS loss combining L_topk-norm and BCE."""
    # Top-k selection for MIL
    k = min(5, len(abnormal_scores))  # Example k value
    topk_abn = torch.topk(abnormal_scores, k, dim=0)[0]
    topk_norm = torch.topk(normal_scores, k, dim=0)[0]
    
    # L_topk-norm component
    N_minus = normal_scores.size(0)
    l_topk_norm = - (1 / N_minus) * torch.sum(torch.log(1 - F.sigmoid(topk_norm)))
    
    # BCE component with pseudo-labels
    bce_loss = F.binary_cross_entropy_with_logits(y_hat, abnormal_scores)
    
    # Total TGS loss
    return l_topk_norm + bce_loss
        
class GSMOE(Module):
    def __init__(self, args, num_expert, dim, device):
        super().__init__()
        self.args = args
        self.N = num_expert
        urdmu = URDMU(dim, flag = "Test", a_nums = 60, n_nums = 60)
        checkpoint = torch.load('model/URDMU/URDMU_UCF/checkpoint.pth', weights_only=False, map_location=device)
        urdmu.load_state_dict(checkpoint['model_state_dict'])
        self.urdmu = urdmu
        self.experts = nn.ModuleList([Expert(dim*2) for _ in range(num_expert)])
        self.gate = Gate(num_expert, dim*2)
        self.bce_classifier = nn.Sequential(nn.Linear(dim*2, 256), nn.GELU(), nn.Linear(256, 128), nn.GELU(), 
                                            nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 1), nn.Sigmoid())
    
    def cal_loss(self, scores, mask=None):
        B, T = scores.shape
        bce = nn.BCELoss()

        scores_A = scores[B//2:]
        scores_N = scores[:B//2]

        k = T//16 + 1
        topk_N = torch.topk(scores_N, k, dim=-1)[0].mean(-1)
        loss_N = bce(topk_N, torch.zeros_like(topk_N).to(scores.device))

        if mask is not None:
            scores_A = scores_A[mask]
        peaks = detect_peaks(scores_A)
        kernels = generate_gaussian_kernels(scores_A, peaks)
        y_hat = compute_y_hat(kernels)
        
        sparsity_loss = torch.sum(torch.abs(scores_A))
        temporal_diff = torch.sum(scores_N[:, 1:] - scores_N[:, :-1]) + torch.sum(scores_A[:, 1:] - scores_A[:, :-1])
        smoothness_loss  = temporal_diff ** 2

        loss = bce(scores_A, y_hat) + loss_N.mean()
        loss_st = sparsity_loss + smoothness_loss

        return loss, loss_st

    
    def forward_loss(self, out, gate_scores, int_anomaly_labels):
        # out: [e1, e2..., en]
        # gate_scores: B T 1
        # int_anomaly_labels: B//2
        int_anomaly_labels = torch.as_tensor(int_anomaly_labels).view(-1)
        B, T, _ = gate_scores.shape
        loss_experts = 0
        loss_experts_st = 0

        loss_gate, loss_gate_st = self.cal_loss(gate_scores.squeeze(-1))

        for i, e_score in enumerate(out):
            mask = (int_anomaly_labels == i)
            if not mask.any():
                continue
            
            loss_e, e_st = self.cal_loss(e_score.squeeze(-1), mask)
            loss_experts += loss_e
            loss_experts_st += e_st
        
        return loss_gate, loss_gate_st, loss_experts, loss_experts_st
            
    def forward(self, x):
        x, pre_urdmu = self.urdmu(x)

        out = []
        for i, expert in enumerate(self.experts):
            anomaly_score = expert(x)
            out.append(anomaly_score)
        gate_scores = torch.cat(out, dim=-1)
        gate_scores = self.gate(gate_scores, x)

        return gate_scores, out