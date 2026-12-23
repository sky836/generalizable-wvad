import os
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
import torch
import torch_npu

import numpy as np
import torch
import torch.nn as nn
import torch
import torch.nn.functional as F

def print_log(log=None, *values, end="\n"):
    print(*values, end=end)
    if log:
        if isinstance(log, str):
            log = open(log, "a")
        print(*values, file=log, end=end)
        log.flush()

def get_batch_label(texts, prompt_text, label_map: dict):
    label_vectors = torch.zeros(0)
    if len(label_map) != 7:
        if len(label_map) == 2:
            for text in texts:
                label_vector = torch.zeros(2)
                if text == 'Normal':
                    label_vector[0] = 1
                else:
                    label_vector[1] = 1
                label_vector = label_vector.unsqueeze(0)
                label_vectors = torch.cat([label_vectors, label_vector], dim=0)
        else:
            for text in texts:
                label_vector = torch.zeros(len(prompt_text))
                if text in label_map:
                    label_text = label_map[text]
                    label_vector[prompt_text.index(label_text)] = 1

                label_vector = label_vector.unsqueeze(0)
                label_vectors = torch.cat([label_vectors, label_vector], dim=0)
    else:
        for text in texts:
            label_vector = torch.zeros(len(prompt_text))
            labels = text.split('-')
            for label in labels:
                if label in label_map:
                    label_text = label_map[label]
                    label_vector[prompt_text.index(label_text)] = 1
            
            label_vector = label_vector.unsqueeze(0)
            label_vectors = torch.cat([label_vectors, label_vector], dim=0)

    return label_vectors

def get_prompt_text(label_map: dict):
    prompt_text = []
    for v in label_map.values():
        prompt_text.append(v)

    return prompt_text

def get_batch_mask(lengths, maxlen):
    batch_size = lengths.shape[0]
    mask = torch.empty(batch_size, maxlen)
    mask.fill_(0)
    for i in range(batch_size):
        if lengths[i] < maxlen:
            mask[i, lengths[i]:maxlen] = 1
    
    return mask.bool()

def random_extract(feat, t_max):
   r = np.random.randint(feat.shape[0] - t_max)
   return feat[r : r+t_max, :]

def uniform_extract(feat, t_max, avg: bool = True):
    new_feat = np.zeros((t_max, feat.shape[1])).astype(np.float32)
    r = np.linspace(0, len(feat), t_max+1, dtype=np.int32)
    if avg == True:
        for i in range(t_max):
            if r[i]!=r[i+1]:
                new_feat[i,:] = np.mean(feat[r[i]:r[i+1],:], 0)
            else:
                new_feat[i,:] = feat[r[i],:]
    else:
        r = np.linspace(0, feat.shape[0]-1, t_max, dtype=np.uint16)
        new_feat = feat[r, :]
            
    return new_feat

def pad(feat, min_len):
    clip_length = feat.shape[0]
    if clip_length <= min_len:
       return np.pad(feat, ((0, min_len - clip_length), (0, 0)), mode='constant', constant_values=0)
    else:
       return feat

def process_feat(feat, length, is_random=False):
    clip_length = feat.shape[0]
    if feat.shape[0] > length:
        if is_random:
            return random_extract(feat, length), length
        else:
            return uniform_extract(feat, length), length
    else:
        return pad(feat, length), clip_length

def process_split(feat, length):
    clip_length = feat.shape[0]
    if clip_length < length:
        return pad(feat, length), clip_length
    else:
        split_num = int(clip_length / length) + 1
        for i in range(split_num):
            if i == 0:
                split_feat = feat[i*length:i*length+length, :].reshape(1, length, feat.shape[1])
            elif i < split_num - 1:
                split_feat = np.concatenate([split_feat, feat[i*length:i*length+length, :].reshape(1, length, feat.shape[1])], axis=0)
            else:
                split_feat = np.concatenate([split_feat, pad(feat[i*length:i*length+length, :], length).reshape(1, length, feat.shape[1])], axis=0)

        return split_feat, clip_length

class AD_Loss(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.bce = nn.BCELoss()
      
        
    def forward(self, result, _label):
        loss = {}

        _label = _label.float()

        triplet = result["triplet_margin"]
        att = result['frame']
        A_att = result["A_att"]
        N_att = result["N_att"]
        A_Natt = result["A_Natt"]
        N_Aatt = result["N_Aatt"]
        kl_loss = result["kl_loss"]
        distance = result["distance"]
        b = _label.size(0)//2
        t = att.size(1)      
        anomaly = torch.topk(att, t//16 + 1, dim=-1)[0].mean(-1)
        anomaly_loss = self.bce(anomaly, _label)

        panomaly = torch.topk(1 - N_Aatt, t//16 + 1, dim=-1)[0].mean(-1)
        panomaly_loss = self.bce(panomaly, torch.ones((b)).to(_label.device))
        
        A_att = torch.topk(A_att, t//16 + 1, dim = -1)[0].mean(-1)
        A_loss = self.bce(A_att, torch.ones((b)).to(_label.device))

        N_loss = self.bce(N_att, torch.ones_like((N_att)).to(_label.device))    
        A_Nloss = self.bce(A_Natt, torch.zeros_like((A_Natt)).to(_label.device))

        cost = anomaly_loss + 0.1 * (A_loss + panomaly_loss + N_loss + A_Nloss) + 0.1 * triplet + 0.001 * kl_loss + 0.0001 * distance

        loss['total_loss'] = cost
        loss['att_loss'] = anomaly_loss
        loss['N_Aatt'] = panomaly_loss
        loss['A_loss'] = A_loss
        loss['N_loss'] = N_loss
        loss['A_Nloss'] = A_Nloss
        loss["triplet"] = triplet
        loss['kl_loss'] = kl_loss
        return cost, loss


class myAD_loss(nn.Module):
    def __init__(self, args, device):
        super().__init__()
        self.args = args
        self.device = device
        self.mse = nn.MSELoss(reduction='none')
        self.bce = nn.BCELoss()
        self.register_buffer("step", torch.zeros(1))
        self.warmup_steps = self.args.warmup_steps
    
    def forward(self, data, lengths=None):
        self.step += self.args.step
        [A_Naug, N_Aaug, N_aug, N_x, N_att, A_att, A_aug, A_segments, N_Aatt, A_Natt, bce_N, bce_A, loss_balance, loss_diff, loss_align, loss_fused_balance] = data
        # b, t, _ = N_x.shape
        t = self.args.visual_length
        b = self.args.batch_size
        # Reconstruction loss
        N_error = self.mse(N_aug, N_x).mean(dim=-1, keepdim=True)  # Lower is better
        A_error = self.mse(A_aug, A_segments).mean(dim=-1, keepdim=True)  # Lower is better
        A_Nerror = self.mse(A_Naug, N_x).mean(dim=-1, keepdim=True)  # Higher is better
        N_Aerror = self.mse(N_Aaug, A_segments).mean(dim=-1, keepdim=True)  # Higher is better
        loss_r = (N_error.mean() + A_error.mean()) + F.relu(1 - A_Nerror.mean() - N_Aerror.mean())
        # Attention loss
        A_att = torch.clamp(A_att, min=1e-6, max=1 - 1e-6)
        N_loss = self.bce(N_att, torch.ones_like((N_att)).to(self.device))
        A_loss = self.bce(A_att, torch.ones_like((A_att)).to(self.device))

        # Gaussian spreading
        # peak_values, peak_indices = torch.topk(1 - N_Aatt, t//16 + 1, dim=-1)
        # point_label = torch.zeros_like(N_Aatt).detach().cpu()
        # point_label = point_label.scatter(1, peak_indices.detach().cpu(), 1.0)
        # expanded_labels = gaussian_kernel_mining(self.args, 1 - N_Aatt, point_label)  # Expand peak neighborhoods
        # splat_labels = temporal_gaussian_splatting(expanded_labels, distribution='normal', args=self.args)  # Gaussian splatting
        # panomaly_loss = self.bce(1-N_Aatt, splat_labels.to(self.device))

        # k = min(t // 16 + 1, lengths[b//2:].min().item())
        k = t // 16 + 1
        panomaly = torch.topk(1 - N_Aatt, k, dim=-1)[0].mean(-1)
        panomaly_loss = self.bce(panomaly, torch.ones_like((panomaly)).to(self.device))  # A -> N: at least one zero
        A_Nloss = self.bce(A_Natt, torch.zeros_like(A_Natt).to(self.device))  # N -> A: all zeros
        loss_attn = N_loss + A_loss + panomaly_loss + A_Nloss
        # Binary classification loss
        loss_bce_n = self.bce(bce_N, torch.zeros_like(bce_N).to(self.device))
        loss_bce_a = self.bce(bce_A, torch.ones_like(bce_A).to(self.device))
        loss_bce = loss_bce_n + loss_bce_a

        w_r, w_attn, w_ba, w_diff, w_align = self.args.w_r, self.args.w_attn, self.args.w_ba, self.args.w_diff, self.args.w_align
        
        # step_factor = self.step.item() / self.warmup_steps
        # w_ba = min(self.args.w_ba / step_factor, step_factor)
        # w_align = min(self.args.w_align / step_factor, step_factor)
        # w_fba = min(self.args.w_fba / step_factor, step_factor)
        # step = 120
        # if self.step >= step:
        #     # decay_rate = 0.95 ** (self.step - step)  
        #     # decay_rate = decay_rate.to(self.device)
        #     # w_ba = w_ba * decay_rate
        #     w_ba = w_ba / 10
        #     w_fba = w_fba / 10

        # loss_balance = torch.log(loss_balance)
        # loss_align = torch.tensor(0)
        # loss_fused_balance = torch.tensor(0)
        loss = loss_bce + w_r*loss_r + w_attn*loss_attn + w_ba*(loss_balance + loss_fused_balance) + w_diff*loss_diff + w_align*loss_align

        return loss, loss_bce, loss_r, loss_attn, loss_balance, loss_diff, loss_align, loss_fused_balance


def print_args(args, logger):
    # Convert args to a dictionary
    args_dict = vars(args)
    
    # Use the longest parameter name to align the columns
    max_key_length = max(len(key) for key in args_dict.keys())
    
    # Format the output
    logger.info("Arguments:")
    logger.info("-" * (max_key_length + 20))  # Print a separator
    for key, value in args_dict.items():
        logger.info(f"{key:<{max_key_length}} : {value}")
    logger.info("-" * (max_key_length + 20))  # Print a separator

def gaussian_kernel_mining(args, score, point_label):
    abn_snippet = point_label.clone().detach()
    abn_ratio = args.lamta
    for b in range(point_label.shape[0]):
        abn_idx = torch.nonzero(point_label[b]).squeeze(1)
        if len(abn_idx) == 0:
            continue

        # most left
        if abn_idx[0] > 0:
            '''pseudo abnormal'''
            for j in range(abn_idx[0]-1, -1, -1):
                abn_thresh = abn_ratio * score[b, abn_idx[0]]
                if score[b, j] >= abn_thresh:
                    abn_snippet[b, j] = 1
                else:
                    break

        # most right
        if abn_idx[-1] < (point_label.shape[1]-1):
            '''pseudo abnormal'''
            for j in range(abn_idx[-1]+1, point_label.shape[1]-1):
                abn_thresh = abn_ratio * score[b, abn_idx[-1]]
                if score[b, j] >= abn_thresh:
                    abn_snippet[b, j] = 1
                else:
                    break
            
        # between
        for i in range(len(abn_idx)-1):
            if abn_idx[i+1] - abn_idx[i] <= 1:
                continue
            '''pseudo abnormal'''
            for j in range(abn_idx[i]+1, abn_idx[i+1]):
                abn_thresh = abn_ratio * score[b, abn_idx[i]]
                if score[b, j] >= abn_thresh:
                    abn_snippet[b, j] = 1
                else:
                    break
            for j in range(abn_idx[i+1]-1, abn_idx[i], -1):
                abn_thresh = abn_ratio * score[b, abn_idx[i+1]]
                if score[b, j] >= abn_thresh:
                    abn_snippet[b, j] = 1
                else:
                    break
    return abn_snippet

def temporal_gaussian_splatting(point_label, distribution='normal', args=None):
    """
    Calculate weights splatted by different gaussian kernels.
    Args:
    - point_label: Input point labels
    - distribution: Distribution type, options are 'normal', 'cauchy', 'laplace', 'exponential', 'lognormal'
    - params: Distribution parameters, a dictionary
    """

    distribution_weight = torch.zeros_like(point_label)
    N = distribution_weight.shape[1]
    eps = 1e-8

    for b in range(point_label.shape[0]):
        abn_idx = torch.nonzero(point_label[b]).squeeze(1)
        if len(abn_idx) == 0:
            continue

        temp_weight = torch.zeros([len(abn_idx), N])

        for i, point in enumerate(abn_idx):
            i_arr = torch.arange(N, dtype=torch.float32)
            h_i = 2 * (i_arr - 1) / (N - 1) - 1
            h_p = 2 * (point - 1) / (N - 1) - 1

            if distribution == 'normal':
                weight = torch.exp(-(h_i - h_p) ** 2 / (2 * args.sigma**2)) / (args.sigma * (2 * np.pi)**0.5)
            elif distribution == 'cauchy':
                weight = 1 / (1 + ((h_i - h_p) / args.gamma)**2) / (np.pi * args.gamma)
            elif distribution == 'laplace':
                weight = 0.5 * torch.exp(-torch.abs(h_i - h_p) / args.b) / args.b
            else:
                raise ValueError("Unsupported distribution type")

            weight = (weight - torch.min(weight)) / (torch.max(weight) - torch.min(weight))
            temp_weight[i, :] = weight

        temp_weight = torch.max(temp_weight, dim=0)[0]
        temp_weight = (temp_weight - torch.min(temp_weight)) / (torch.max(temp_weight) - torch.min(temp_weight) + eps)
        distribution_weight[b, :] = temp_weight

    return distribution_weight