from collections import OrderedDict
import copy
import math

import torch
import torch_npu

import torch
import torch.nn.functional as F
from torch import Tensor, nn
# from fmoe import FMoETransformerMLP

# from fmoe.gates.base_gate import BaseGate
# from fmoe import FMoE

class Gate(nn.Module):
    def __init__(
        self, d_model, num_experts, top_k, epsilon: float = 1e-6):
        super().__init__()
        self.top_k = top_k
        self.d_model = d_model
        self.num_experts = num_experts
        self.epsilon = epsilon
        self.w_gate = nn.Linear(d_model, num_experts)
        self.loss = None
    
    def cv_squared(self, x):
        eps = 1e-10
        # if only num_expert = 1
        if x.shape[0] == 1:
            return torch.Tensor([0])
        return x.float().var() / (x.float().mean() ** 2 + eps)

    def forward(self, x, mask=None, int_anomaly_labels=None, nums_anomaly=0):
        N, D = x.shape
        gate = self.w_gate(x)       

        importance = gate.sum(0)           

        align_loss = None  # Expert Category Alignment Loss
        if int_anomaly_labels is not None and mask is not None and nums_anomaly >= 2:
            temp_gate = F.softmax(gate, dim=-1)
            pred_scores = temp_gate[torch.arange(N), int_anomaly_labels]
            align_loss =  1 / (pred_scores.mean() + self.epsilon)

            mask = mask.to(gate.device).float() 
            gate = gate + (1 - mask) * (-1e9)  # mask out unwanted experts

            importance = importance[nums_anomaly:]  # only balance common experts
           
        aux_loss = self.cv_squared(importance)

        gate_top_k_val, gate_top_k_idx = gate.topk(self.top_k, dim=-1)  # both (N, K)
        
        gate_top_k_val = F.softmax(gate_top_k_val, dim=-1)

        return gate_top_k_idx, gate_top_k_val, aux_loss, align_loss


class SparseMoE(nn.Module):
    def __init__(self, d_model, num_expert, moe_top_k, ssm_dim, out_dim, nums_anomaly=1, capacity_factor=1.0):
        super(SparseMoE, self).__init__()
        self.gate = Gate(d_model, num_expert, moe_top_k)
        self.experts = nn.ModuleList([ScoreExpert(ssm_dim, d_model, out_dim) for _ in range(num_expert)])
        self.top_k = moe_top_k
        self.capacity_factor = capacity_factor
        self.num_experts = num_expert
        self.nums_anomaly=nums_anomaly
        self.out_dim = out_dim
    
    def forward(self, x, mask=None, int_anomaly_labels=None):
        B, T, D = x.shape
        final_output = torch.zeros_like(x)

        N = B*T
        x = x.reshape(-1, D)

        if mask is not None and int_anomaly_labels is not None:
            mask = mask.unsqueeze(1).expand(B, T, self.num_experts)
            int_anomaly_labels = int_anomaly_labels.unsqueeze(1).expand(B, T).reshape(-1)
            mask = mask.reshape(-1, self.num_experts)
        gate_top_k_idx, gate_top_k_val, aux_loss, align_loss = self.gate(x, mask, int_anomaly_labels, self.nums_anomaly)


        tokens_per_batch = N * self.top_k
        expert_capacity = int((tokens_per_batch / self.num_experts) * self.capacity_factor)

        updates = torch.zeros(N, self.out_dim, device=x.device, dtype=x.dtype)

        for i, expert in enumerate(self.experts):
            expert_pos = (gate_top_k_idx == i)
            expert_mask = expert_pos.any(dim=-1)
            flat_mask = expert_mask.view(-1)
            selected_indices = torch.nonzero(flat_mask).squeeze(-1)

            # limited_indices = selected_indices[:expert_capacity] if selected_indices.numel() > expert_capacity else selected_indices
            limited_indices = selected_indices
            if limited_indices.numel() > 0:
                expert_input = x[limited_indices]
                expert_output = expert(expert_input)

                expert_pos = expert_pos[limited_indices]
                limited_gate_top_k_val = gate_top_k_val[limited_indices]
                gating_scores = limited_gate_top_k_val[expert_pos].unsqueeze(1)
                weighted_output = expert_output * gating_scores

                updates.index_add_(0, limited_indices, weighted_output)

        final_output = updates.view(B, T, self.out_dim)

        return final_output, aux_loss, align_loss


class ScoreExpert(nn.Module):
    def __init__(self, hidden_dim, dim, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim), 
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim)
        )

    def forward(self, x):
        score = self.net(x)
        return score

def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])



