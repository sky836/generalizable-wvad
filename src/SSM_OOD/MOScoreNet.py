import math
import os
import sys

import numpy as np

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

from URDMU.URDMU import Memory_Unit
from VADCLip.ClipVad import Transformer

from collections import OrderedDict

import torch

import torch
import torch.nn.functional as F
from torch import nn
from utils.layers import GraphConvolution, DistanceAdj
from contextlib import contextmanager

class ConditionalLayerNorm(nn.Module):
    def __init__(self, D, num_scales):
        super().__init__()
        self.ln = nn.LayerNorm(D, elementwise_affine=False)

        self.embed = nn.Embedding(num_scales, D * 2)
        self.embed.weight.data[:, :D].normal_(1, 0.02)
        self.embed.weight.data[:, D:].zero_()
        
    def forward(self, x, y):
        h = self.ln(x)
        params = self.embed(y)
        gamma, beta = params.chunk(2, dim=-1)

        out = gamma[None, :, :] * h + beta[None, :, :]
            
        return out

class LayerNorm(nn.LayerNorm):

    def forward(self, x: torch.Tensor):
        orig_type = x.dtype
        ret = super().forward(x.type(torch.float32))
        return ret.type(orig_type)


class QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor):
        return x * torch.sigmoid(1.702 * x)

class NoiseEmbedding(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.emb_dim = emb_dim
        half_dim = emb_dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(0, half_dim, dtype=torch.float32) / half_dim)
        self.register_buffer("freqs", freqs)  # shape (half_dim,)

        self.mlp = nn.Sequential(
            nn.Linear(emb_dim, emb_dim * 4),
            nn.SiLU(),
            nn.Linear(emb_dim * 4, emb_dim)
        )

    def forward(self, sigma):
        """
        sigma: (B,) or (B,1)  
        returns: (B, emb_dim)
        """
        sigma = sigma.float()
        sigma = sigma.view(sigma.shape[0], -1)[:, 0]
        # compute sin/cos features
        # (B, 1) * (half_dim,) -> (B, half_dim)
        args = sigma.unsqueeze(1) * self.freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)  # (B, emb_dim)
        return self.mlp(emb)  # (B, emb_dim)


class ResidualAttentionBlock(nn.Module):
    def __init__(self, d_model, n_head, num_scales):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_head)
        self.ln_1 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(d_model, d_model * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(d_model * 4, d_model))
        ]))
        self.ln_2 = nn.LayerNorm(d_model)

        self.ada_ln_attn = nn.Linear(d_model, d_model * 2)  # For scale1, shift1
        self.ada_ln_ffn  = nn.Linear(d_model, d_model * 2)  # For scale2, shift2

    def attention(self, x):
        self.attn_mask =  None
        return self.attn(x, x, x, need_weights=False, attn_mask=self.attn_mask)[0]

    def forward(self, x, sigma_emb):
        # σ embedding to (scale, shift) for attention LN
        scale1, shift1 = self.ada_ln_attn(sigma_emb).chunk(2, dim=-1)
        scale1 = scale1.unsqueeze(0)  # (1,B,C)  for broadcasting
        shift1 = shift1.unsqueeze(0)
        x = x + self.attention(self.ln_1(x))*((1 + scale1) + shift1)

        scale2, shift2 = self.ada_ln_ffn(sigma_emb).chunk(2, dim=-1)
        scale2 = scale2.unsqueeze(0)
        shift2 = shift2.unsqueeze(0)
        x = x + self.mlp(self.ln_2(x))*((1 + scale2) + shift2)
        return x


class ncsn(nn.Module):
    def __init__(self, width, visual_length, layers, heads, num_scales, device):
        super().__init__()
        self.device = device
        self.width = width
        self.visual_length = visual_length
        self.layers = layers
        self.resblocks = nn.ModuleList([
            ResidualAttentionBlock(width, heads, num_scales) 
            for _ in range(layers)
        ])
        self.frame_position_embeddings = nn.Embedding(visual_length, width)
        nn.init.normal_(self.frame_position_embeddings.weight, std=0.01)
        half_w = width // 2
        self.gc1 = GraphConvolution(width, half_w, residual=True)
        self.gc2 = GraphConvolution(half_w, half_w, residual=True)
        self.gc3 = GraphConvolution(width, half_w, residual=True)
        self.gc4 = GraphConvolution(half_w, half_w, residual=True)
        self.disAdj = DistanceAdj(device)
        self.linear = nn.Linear(width, width)
        self.gelu = QuickGELU()

        self.sigma_emb = NoiseEmbedding(width)
        self.gc1_film = nn.Linear(width, width)
        self.gc2_film = nn.Linear(width, width)
        self.gc3_film = nn.Linear(width, width)
        self.gc4_film = nn.Linear(width, width)
        self.out_film = nn.Linear(width, width*2)
    
    def adj4(self, x, seq_len):
        soft = nn.Softmax(1)
        x2 = x.matmul(x.permute(0, 2, 1)) # B*T*T
        x_norm = torch.norm(x, p=2, dim=2, keepdim=True)  # B*T*1
        x_norm_x = x_norm.matmul(x_norm.permute(0, 2, 1))
        x2 = x2/(x_norm_x+1e-20)
        output = torch.zeros_like(x2)
        if seq_len is None:
            for i in range(x.shape[0]):
                tmp = x2[i]
                adj2 = tmp
                adj2 = F.threshold(adj2, 0.7, 0)
                adj2 = soft(adj2)
                output[i] = adj2
        else:
            for i in range(len(seq_len)):
                tmp = x2[i, :seq_len[i], :seq_len[i]]
                adj2 = tmp
                adj2 = F.threshold(adj2, 0.7, 0)
                adj2 = soft(adj2)
                output[i, :seq_len[i], :seq_len[i]] = adj2

        return output

    def forward(self, images, lengths, y):
        position_ids = torch.arange(images.shape[1], device=self.device)
        position_ids = position_ids.unsqueeze(0).expand(images.shape[0], -1)
        frame_position_embeddings = self.frame_position_embeddings(position_ids)
        frame_position_embeddings = frame_position_embeddings.permute(1, 0, 2)
        x = images.permute(1, 0, 2) + frame_position_embeddings

        sigma_emb = self.sigma_emb(y)
        for block in self.resblocks:
            x = block(x, sigma_emb)

        x = x.permute(1, 0, 2)
        # x = images
        # adj = self.adj4(x, lengths).to(self.device)
        # disadj = self.disAdj(x.shape[0], x.shape[1]).to(self.device)

        # scale1, shift1 = self.gc1_film(sigma_emb).chunk(2, -1)
        # scale2, shift2 = self.gc2_film(sigma_emb).chunk(2, -1)
        # scale3, shift3 = self.gc3_film(sigma_emb).chunk(2, -1)
        # scale4, shift4 = self.gc4_film(sigma_emb).chunk(2, -1)
        # x1_h = self.gelu(self.gc1(x, adj)* (1 + scale1.unsqueeze(1)) + shift1.unsqueeze(1))
        # x2_h = self.gelu(self.gc3(x, disadj)* (1 + scale3.unsqueeze(1)) + shift3.unsqueeze(1))

        # x1 = self.gelu(self.gc2(x1_h, adj)* (1 + scale2.unsqueeze(1)) + shift2.unsqueeze(1))
        # x2 = self.gelu(self.gc4(x2_h, disadj)* (1 + scale4.unsqueeze(1)) + shift4.unsqueeze(1))

        # x = torch.cat((x1, x2), 2)

        # # scale, shift = self.out_film(sigma_emb).chunk(2,-1)
        # # x = self.linear(x) * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

        # x = self.linear(x)

        return x

class MLPBlock(nn.Module):
    def __init__(self, in_features, out_features, hidden_features=None,
                 bias=True, residual=True, act=nn.ReLU):
        super().__init__()

        hidden_features = hidden_features or out_features

        self.fc1 = nn.Linear(in_features, out_features, bias=bias)
        self.act = act()

        # ===== residual =====
        if not residual:
            self.residual = lambda x: 0
        elif in_features == out_features:
            self.residual = lambda x: x
        else:
            self.residual = nn.Linear(in_features, out_features, bias=False)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.fc1.weight)
        if self.fc1.bias is not None:
            nn.init.constant_(self.fc1.bias, 0.)

    def forward(self, x):
        """
        x: [B, N, C]
        """
        out = self.fc1(x)

        return out + self.residual(x)

    def __repr__(self):
        return f"{self.__class__.__name__} ({self.fc1.in_features} -> {self.fc2.out_features})"

class ncsn_mlp(nn.Module):
    def __init__(self, width, visual_length, layers, heads, num_scales, device):
        super().__init__()
        self.device = device
        self.width = width
        self.visual_length = visual_length
        self.layers = layers
        half_w = width // 2
        self.gc1 = MLPBlock(width, half_w)
        self.gc2 = MLPBlock(half_w, half_w)
        self.gc3 = MLPBlock(width, half_w)
        self.gc4 = MLPBlock(half_w, half_w)
        
        self.linear = nn.Linear(width, width)
        self.gelu = QuickGELU()

        self.sigma_emb = NoiseEmbedding(width)
        self.gc1_film = nn.Linear(width, width)
        self.gc2_film = nn.Linear(width, width)
        self.gc3_film = nn.Linear(width, width)
        self.gc4_film = nn.Linear(width, width)
        self.out_film = nn.Linear(width, width*2)

    def forward(self, images, lengths, y):
        sigma_emb = self.sigma_emb(y)
        x = images

        scale1, shift1 = self.gc1_film(sigma_emb).chunk(2, -1)
        scale2, shift2 = self.gc2_film(sigma_emb).chunk(2, -1)
        scale3, shift3 = self.gc3_film(sigma_emb).chunk(2, -1)
        scale4, shift4 = self.gc4_film(sigma_emb).chunk(2, -1)
        x1_h = self.gelu(self.gc1(x)* (1 + scale1.unsqueeze(1)) + shift1.unsqueeze(1))
        x2_h = self.gelu(self.gc3(x)* (1 + scale3.unsqueeze(1)) + shift3.unsqueeze(1))

        x1 = self.gelu(self.gc2(x1_h)* (1 + scale2.unsqueeze(1)) + shift2.unsqueeze(1))
        x2 = self.gelu(self.gc4(x2_h)* (1 + scale4.unsqueeze(1)) + shift4.unsqueeze(1))

        x = torch.cat((x1, x2), 2)

        # scale, shift = self.out_film(sigma_emb).chunk(2,-1)
        # x = self.linear(x) * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

        x = self.linear(x)

        return x

class TextCrossAttention(nn.Module):
    def __init__(self, dim, text_dim, heads=8, dropout=0.0):
        super().__init__()
        self.norm = nn.LayerNorm(dim)

        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=heads,
            dropout=dropout,
            batch_first=True,
        )

        self.text_proj = nn.Linear(text_dim, dim)

        # Initialize to zero so the initial mapping is close to the identity
        nn.init.zeros_(self.attn.out_proj.weight)
        nn.init.zeros_(self.attn.out_proj.bias)

    def forward(self, x, text_emb=None):
        """
        x: (B, T, D)
        text_emb:
            - None
            - (B, text_dim)        -> one vector per text
            - (B, L, text_dim)     -> token-level text features
        """
        if text_emb is None:
            return x

        h = self.norm(x)

        # Standardize the shape to (B, L, D)
        if text_emb.dim() == 2:
            text_emb = text_emb[:, None, :]  # (B, 1, text_dim)

        kv = self.text_proj(text_emb)

        out, _ = self.attn(
            query=h,      # (B, T, D)
            key=kv,       # (B, L, D)
            value=kv,
        )

        return x + out
    

class Down(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels=in_dim,
            out_channels=out_dim,
            kernel_size=3,
            stride=2,
            padding=1
        )

    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.conv(x)
        return x.transpose(1, 2)


class Up(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.conv = nn.ConvTranspose1d(
            in_channels=in_dim,
            out_channels=out_dim,
            kernel_size=4,
            stride=2,
            padding=1
        )

    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.conv(x)
        return x.transpose(1, 2)


class SMF(nn.Module):
    def __init__(self, dim, sigma_dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.proj = nn.Linear(sigma_dim, dim * 2)
        self.act = nn.ELU()

        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x, temb):
        h = self.norm(x)

        temb = self.act(self.proj(temb))
        scale, shift = temb.chunk(2, dim=1)

        h = h * (1 + scale[:, None, :]) + shift[:, None, :]
        return h

class SMFBlock(nn.Module):
    def __init__(self, dim, sigma_dim):
        super().__init__()
        self.conv = nn.Conv1d(dim, dim, kernel_size=3, padding=1)
        self.smf = SMF(dim, sigma_dim)

    def forward(self, x, temb):
        h = x.transpose(1, 2)
        h = self.conv(h)
        h = h.transpose(1, 2)
        h = self.smf(h, temb)
        return x + h

class NCSN(nn.Module):
    def __init__(self, depth, dim, sigma_dim):
        super().__init__()

        base_dim = dim // 2
        self.in_proj = nn.Linear(dim, base_dim)

        # encoder
        self.enc_blocks = nn.ModuleList()
        self.downs = nn.ModuleList()

        dims = [base_dim]
        for _ in range(depth):
            self.enc_blocks.append(SMFBlock(dims[-1], sigma_dim))
            self.downs.append(Down(dims[-1], dims[-1] * 2))
            dims.append(dims[-1] * 2)

        # middle
        self.mid_block = SMFBlock(dims[-1], sigma_dim)

        # decoder
        self.ups = nn.ModuleList()
        self.dec_blocks = nn.ModuleList()

        for i in reversed(range(depth)):
            self.ups.append(Up(dims[i + 1], dims[i]))
            self.dec_blocks.append(SMFBlock(dims[i], sigma_dim))

        # output
        self.out_proj = nn.Linear(base_dim, dim)
        self.sigma_proj = nn.Linear(sigma_dim, dim * 2)

    def forward(self, x, temb):
        h = self.in_proj(x)
        skips = []

        # encoder
        for block, down in zip(self.enc_blocks, self.downs):
            h = block(h, temb)
            skips.append(h)
            h = down(h)

        # middle
        h = self.mid_block(h, temb)

        # decoder
        for up, block in zip(self.ups, self.dec_blocks):
            h = up(h)
            skip = skips.pop()
            h = h + skip
            h = block(h, temb)
        
        h = self.out_proj(h)
        temb = self.sigma_proj(temb)
        scale, shift = temb.chunk(2, dim=1)
        h = h * (1 + scale[:, None, :]) + shift[:, None, :]

        return h

class ncsn_trans(nn.Module):
    def __init__(self, width, visual_length, layers, heads, num_scales, device):
        super().__init__()
        self.device = device
        self.width = width
        self.visual_length = visual_length
        self.layers = layers
        self.resblocks = nn.ModuleList([
            ResidualAttentionBlock(width, heads, num_scales) 
            for _ in range(layers)
        ])
        self.frame_position_embeddings = nn.Embedding(visual_length, width)
        nn.init.normal_(self.frame_position_embeddings.weight, std=0.01)
        self.linear = nn.Linear(width, width)
        self.gelu = QuickGELU()

        self.sigma_emb = NoiseEmbedding(width)

    def forward(self, images, y):
        position_ids = torch.arange(images.shape[1], device=self.device)
        position_ids = position_ids.unsqueeze(0).expand(images.shape[0], -1)
        frame_position_embeddings = self.frame_position_embeddings(position_ids)
        frame_position_embeddings = frame_position_embeddings.permute(1, 0, 2)
        x = images.permute(1, 0, 2) + frame_position_embeddings

        sigma_emb = self.sigma_emb(y)
        for block in self.resblocks:
            x = block(x, sigma_emb)

        x = x.permute(1, 0, 2)

        return x

class LoRALinear(nn.Module):
    def __init__(self, original_linear, r=4, lora_alpha=2):
        super().__init__()
        self.original_linear = original_linear  
        self.lora_A = nn.Parameter(torch.zeros((r, original_linear.in_features)))
        self.lora_B = nn.Parameter(torch.zeros((original_linear.out_features, r)))
        self.scaling = lora_alpha
        self.use_lora = True  
        
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    @property
    def weight(self):
        return self.original_linear.weight

    @property
    def bias(self):
        return self.original_linear.bias

    @property
    def in_features(self):
        return self.original_linear.in_features

    @property
    def out_features(self):
        return self.original_linear.out_features

    def forward(self, x):
        if not self.use_lora:
            return self.original_linear(x)

        return self.original_linear(x) + (x @ self.lora_A.t() @ self.lora_B.t()) * self.scaling
    
class baseline(nn.Module):
    def __init__(self, embed_dim, visual_length, visual_width, visual_head, visual_layers, attn_window,
                 layer_ncsn, head_ncsn, num_sigmas, ldSample_lr, n_steps_each, device, margin,
                 anneal_power, path_n, r, lora_alpha, window_size_n, window_size_a):
        super().__init__()
        self.flag = 'Train'
        self.visual_length = visual_length
        self.visual_width = visual_width
        self.embed_dim = embed_dim
        self.attn_window = attn_window
        self.device = device
        self.num_sigmas = num_sigmas
        self.ldSample_lr = ldSample_lr
        self.n_steps_each = n_steps_each
        self.anneal_power = anneal_power
        self.path_n = path_n
        self.window_size_n = window_size_n
        self.window_size_a = window_size_a

        d_model = visual_width * 2
        # d_model = visual_width

        self.temporal = Transformer(
            width=d_model,
            layers=visual_layers,
            heads=visual_head,
            attn_mask=self.build_attention_mask(self.attn_window)
        )

        width = int(d_model/2)
        self.gc1 = GraphConvolution(d_model, width, residual=True)
        self.gc2 = GraphConvolution(width, width, residual=True)
        self.gc3 = GraphConvolution(d_model, width, residual=True)
        self.gc4 = GraphConvolution(width, width, residual=True)
        self.disAdj = DistanceAdj(device)
        self.linear = nn.Linear(d_model, visual_width)
        self.gelu = QuickGELU()

        self.bce_classifier = nn.Sequential(nn.Linear(visual_width, visual_width), nn.ReLU(), nn.Linear(visual_width, 1), nn.Sigmoid())
       
        self.bce = nn.BCELoss()

        self.frame_position_embeddings = nn.Embedding(visual_length, visual_width)
        self.initialize_parameters()

    def initialize_parameters(self):
        nn.init.normal_(self.frame_position_embeddings.weight, std=0.01)

    def build_attention_mask(self, attn_window):
        mask = torch.empty(self.visual_length, self.visual_length)
        mask.fill_(float('-inf'))
        for i in range(int(self.visual_length / attn_window)):
            if (i + 1) * attn_window < self.visual_length:
                mask[i * attn_window: (i + 1) * attn_window, i * attn_window: (i + 1) * attn_window] = 0
            else:
                mask[i * attn_window: self.visual_length, i * attn_window: self.visual_length] = 0

        return mask

    def adj4(self, x, seq_len):
        soft = nn.Softmax(1)
        x2 = x.matmul(x.permute(0, 2, 1)) # B*T*T
        x_norm = torch.norm(x, p=2, dim=2, keepdim=True)  # B*T*1
        x_norm_x = x_norm.matmul(x_norm.permute(0, 2, 1))
        x2 = x2/(x_norm_x+1e-20)

        output = torch.zeros_like(x2)
        if seq_len is None:
            for i in range(x.shape[0]):
                tmp = x2[i]
                adj2 = tmp
                adj2 = F.threshold(adj2, 0.7, 0)
                adj2 = soft(adj2)
                output[i] = adj2
        else:
            for i in range(len(seq_len)):
                tmp = x2[i, :seq_len[i], :seq_len[i]]
                adj2 = tmp
                adj2 = F.threshold(adj2, 0.7, 0)
                adj2 = soft(adj2)
                output[i, :seq_len[i], :seq_len[i]] = adj2

        return output

    def encode_video(self, images, lengths):
        images = images.to(torch.float)
        batch_size, max_T, _ = images.shape
        position_ids = torch.arange(max_T, device=self.device).unsqueeze(0).expand(batch_size, -1)
        frame_position_embeddings = self.frame_position_embeddings(position_ids).permute(1, 0, 2)

        images = torch.cat([images.permute(1, 0, 2), frame_position_embeddings], dim=-1)
        # images = images.permute(1, 0, 2) + frame_position_embeddings

        x, _ = self.temporal((images, None))
        x = x.permute(1, 0, 2)
        adj = self.adj4(x, lengths).to(self.device)
        disadj = self.disAdj(x.shape[0], x.shape[1]).to(self.device)
        x1_h = self.gelu(self.gc1(x, adj))
        x2_h = self.gelu(self.gc3(x, disadj))

        x1 = self.gelu(self.gc2(x1_h, adj))
        x2 = self.gelu(self.gc4(x2_h, disadj))

        x = torch.cat((x1, x2), 2)
        x = self.linear(x)

        return x
    
    def score_constrain(self, scores, window_size):
        scores = torch.sigmoid(scores)
        # smooth_loss = torch.mean((scores[:, 1:] - scores[:, :-1])**2)
        x = scores.permute(0, 2, 1)
        mu = F.avg_pool1d(x, kernel_size=window_size, stride=1, padding=window_size//2)
        mu_sq = F.avg_pool1d(x**2, kernel_size=window_size, stride=1, padding=window_size//2)
        var = mu_sq - mu**2
        smooth_loss = torch.mean(var)

        sparse_loss = torch.mean(scores, dim=1)

        smooth_loss = smooth_loss.mean()
        sparse_loss = sparse_loss.mean()

        return smooth_loss, sparse_loss
    
    def bce_loss(self, x_n, x_a):
        B, T, _ = x_n.shape

        n_cls = torch.cat([x_n], dim=-1)
        a_cls = torch.cat([x_a], dim=-1)

        n_bce = self.bce_classifier(n_cls)  # b, t, 1
        a_bce = self.bce_classifier(a_cls)

        anomaly_score_n = n_bce
        anomaly_score_a = a_bce


        k = x_n.shape[1]//16 + 1
        anomaly_score_a_topk = torch.topk(anomaly_score_a, k, dim=1)[0]   # b, k

        loss_bce_n = self.bce(anomaly_score_n, torch.zeros_like(anomaly_score_n).to(self.device))
        loss_bce_a = self.bce(anomaly_score_a_topk, torch.ones_like(anomaly_score_a_topk).to(self.device))

        loss_bce = loss_bce_n + loss_bce_a

        smooth_loss_n, sparse_loss_n = self.score_constrain(n_bce, self.window_size_n)
        smooth_loss_a, sparse_loss_a = self.score_constrain(a_bce, self.window_size_a)

        smooth_loss = smooth_loss_n + smooth_loss_a
        sparse_loss = sparse_loss_n + sparse_loss_a

        return loss_bce, smooth_loss, sparse_loss
    
    def forward(self, visual, lengths, data_aug=False):
        b, t, d = visual.shape
        x = self.encode_video(torch.cat([visual], dim=-1), lengths)

        if self.flag == 'Train':
            N_visual, A_visual = visual[:b//2], visual[b//2:]
            N_x, A_x = x[:b//2], x[b//2:]
            N_l, A_l = lengths[:b//2], lengths[b//2:]
            
            sigma_0 = torch.zeros(N_visual.shape[0], device=visual.device, dtype=visual.dtype)

            if data_aug:
                split = b // 4
                real_N_v, aug_N_v = N_visual[:split], N_visual[split:]
                real_N_l, aug_N_l = N_l[:split], N_l[split:]
                real_A_v, aug_A_v = A_visual[:split], A_visual[split:]
                real_A_l, aug_A_l = A_l[:split], A_l[split:]
                real_N_x, aug_N_x = N_x[:split], N_x[split:]
                real_A_x, aug_A_x = A_x[:split], A_x[split:]
                sigma_0 = sigma_0[:split]
            else:
                real_N_v, real_A_v = N_visual, A_visual
                real_N_x, real_A_x = N_x, A_x
                real_N_l, real_A_l = N_l, A_l
            
            loss_b, smooth_loss, sparse_loss = self.bce_loss(real_N_x, real_A_x)

            loss_b_samples = torch.tensor(0.0, device=visual.device)
            loss_c_samples = torch.tensor(0.0, device=visual.device)
            loss_c = torch.tensor(0.0, device=visual.device)

            return loss_b, loss_c, loss_b_samples, loss_c_samples, smooth_loss, sparse_loss
        else:
            x_cls = torch.cat([x], dim=-1)
            bce_x = self.bce_classifier(x_cls)

            anomaly_score = bce_x

            return anomaly_score

class ScoreNet(nn.Module):
    def __init__(self, embed_dim, visual_length, visual_width, visual_head, visual_layers, attn_window,
                 layer_ncsn, head_ncsn, num_sigmas, ldSample_lr, n_steps_each, device, margin,
                 anneal_power, path_n, r, lora_alpha, window_size_n, window_size_a):
        super().__init__()
        self.flag = 'Train'
        self.visual_length = visual_length
        self.visual_width = visual_width
        self.embed_dim = embed_dim
        self.attn_window = attn_window
        self.device = device
        self.num_sigmas = num_sigmas
        self.ldSample_lr = ldSample_lr
        self.n_steps_each = n_steps_each
        self.anneal_power = anneal_power
        self.path_n = path_n
        self.window_size_n = window_size_n
        self.window_size_a = window_size_a
        self.margin = margin

        d_model = visual_width * 2
        # d_model = visual_width

        self.temporal = Transformer(
            width=d_model,
            layers=visual_layers,
            heads=visual_head,
            attn_mask=self.build_attention_mask(self.attn_window)
        )

        width = int(d_model/2)
        self.gc1 = GraphConvolution(d_model, width, residual=True)
        self.gc2 = GraphConvolution(width, width, residual=True)
        self.gc3 = GraphConvolution(d_model, width, residual=True)
        self.gc4 = GraphConvolution(width, width, residual=True)
        self.disAdj = DistanceAdj(device)
        self.linear = nn.Linear(d_model, visual_width)
        self.gelu = QuickGELU()

        self.N_scoreNet = ncsn_trans(visual_width, visual_length, layer_ncsn, head_ncsn, num_sigmas, device)

        self.bce_classifier = nn.Sequential(nn.Linear(visual_width, visual_width), nn.ReLU(), nn.Linear(visual_width, 1), nn.Sigmoid())
        self.w_x = nn.Linear(visual_width, 1)
        self.w_grad = nn.Linear(visual_width, 1)
       
        self.bce = nn.BCELoss()

        self.frame_position_embeddings = nn.Embedding(visual_length, visual_width)
        self.initialize_parameters()

        self.load_pretrain_ncsn()
        self.inject_lora(r=r, lora_alpha=lora_alpha)
    
    def load_pretrain_ncsn(self):
        print(f"Loading pretrained Normal ScoreNet from {self.path_n}...")
        state_dict_n = torch.load(self.path_n, map_location=self.device)
        self.N_scoreNet.load_state_dict(state_dict_n['model_state_dict'])

        for param in self.N_scoreNet.parameters():
            param.requires_grad = False
        self.N_scoreNet.eval() 

        print("Pretrained NCSN models loaded and frozen successfully.")
    
    def inject_lora(self, r=4, lora_alpha=8):
        def replace_with_lora(model):
            for name, module in model.named_modules():
                if isinstance(module, nn.Linear):
                    parent_name = ".".join(name.split(".")[:-1])
                    child_name = name.split(".")[-1]
                    parent = model.get_submodule(parent_name) if parent_name else model
                    
                    new_module = LoRALinear(module, r=r, lora_alpha=lora_alpha)
                    setattr(parent, child_name, new_module)

        replace_with_lora(self.N_scoreNet)
        print(f"LoRA injected with rank {r}")
    
    @contextmanager
    def original_mode(self):
        prev_states = {}
        for name, m in self.named_modules():
            if isinstance(m, LoRALinear):
                prev_states[name] = m.use_lora
                m.use_lora = False
        try:
            yield
        finally:
            for name, m in self.named_modules():
                if isinstance(m, LoRALinear):
                    m.use_lora = prev_states[name]

    def initialize_parameters(self):
        nn.init.normal_(self.frame_position_embeddings.weight, std=0.01)

    def build_attention_mask(self, attn_window):
        mask = torch.empty(self.visual_length, self.visual_length)
        mask.fill_(float('-inf'))
        for i in range(int(self.visual_length / attn_window)):
            if (i + 1) * attn_window < self.visual_length:
                mask[i * attn_window: (i + 1) * attn_window, i * attn_window: (i + 1) * attn_window] = 0
            else:
                mask[i * attn_window: self.visual_length, i * attn_window: self.visual_length] = 0

        return mask

    def adj4(self, x, seq_len):
        soft = nn.Softmax(1)
        x2 = x.matmul(x.permute(0, 2, 1)) # B*T*T
        x_norm = torch.norm(x, p=2, dim=2, keepdim=True)  # B*T*1
        x_norm_x = x_norm.matmul(x_norm.permute(0, 2, 1))
        x2 = x2/(x_norm_x+1e-20)

        output = torch.zeros_like(x2)
        if seq_len is None:
            for i in range(x.shape[0]):
                tmp = x2[i]
                adj2 = tmp
                adj2 = F.threshold(adj2, 0.7, 0)
                adj2 = soft(adj2)
                output[i] = adj2
        else:
            for i in range(len(seq_len)):
                tmp = x2[i, :seq_len[i], :seq_len[i]]
                adj2 = tmp
                adj2 = F.threshold(adj2, 0.7, 0)
                adj2 = soft(adj2)
                output[i, :seq_len[i], :seq_len[i]] = adj2

        return output

    def encode_video(self, images, lengths):
        images = images.to(torch.float)
        batch_size, max_T, _ = images.shape
        position_ids = torch.arange(max_T, device=self.device).unsqueeze(0).expand(batch_size, -1)
        frame_position_embeddings = self.frame_position_embeddings(position_ids).permute(1, 0, 2)

        images = torch.cat([images.permute(1, 0, 2), frame_position_embeddings], dim=-1)
        # images = images.permute(1, 0, 2) + frame_position_embeddings

        x, _ = self.temporal((images, None))
        x = x.permute(1, 0, 2)
        adj = self.adj4(x, lengths).to(self.device)
        disadj = self.disAdj(x.shape[0], x.shape[1]).to(self.device)
        x1_h = self.gelu(self.gc1(x, adj))
        x2_h = self.gelu(self.gc3(x, disadj))

        x1 = self.gelu(self.gc2(x1_h, adj))
        x2 = self.gelu(self.gc4(x2_h, disadj))

        x = torch.cat((x1, x2), 2)
        x = self.linear(x)

        return x
    
    def contrastive_loss(self, gradN, gradA):
        score_N = gradN.abs().mean(dim=-1)  # b, t
        score_A = gradA.abs().mean(dim=-1)

        mean_score_N = score_N.mean(dim=-1) # [b]
        mean_score_A = score_A.mean(dim=-1) # [b]

        target = torch.ones_like(mean_score_N)
        loss_c = torch.nn.functional.margin_ranking_loss(
            mean_score_A, mean_score_N, target, margin=self.margin
        )

        return loss_c
    
    def score_constrain(self, scores, window_size):
        scores = torch.sigmoid(scores)
        # smooth_loss = torch.mean((scores[:, 1:] - scores[:, :-1])**2)
        x = scores.permute(0, 2, 1)
        mu = F.avg_pool1d(x, kernel_size=window_size, stride=1, padding=window_size//2)
        mu_sq = F.avg_pool1d(x**2, kernel_size=window_size, stride=1, padding=window_size//2)
        var = mu_sq - mu**2
        smooth_loss = torch.mean(var)

        sparse_loss = torch.mean(scores, dim=1)

        smooth_loss = smooth_loss.mean()
        sparse_loss = sparse_loss.mean()

        return smooth_loss, sparse_loss
    
    def bce_loss(self, x_n, grad_n, x_a, grad_a):
        B, T, _ = x_n.shape

        n_cls = torch.cat([x_n], dim=-1)
        a_cls = torch.cat([x_a], dim=-1)

        n_bce = self.bce_classifier(n_cls)  # b, t, 1
        a_bce = self.bce_classifier(a_cls)

        grad_n_avg = grad_n.abs().mean(dim=-1).unsqueeze(-1)
        grad_a_avg = grad_a.abs().mean(dim=-1).unsqueeze(-1)

        n_score = (grad_n_avg - grad_n_avg.min()) / (grad_n_avg.max() - grad_n_avg.min() + 1e-8)
        a_score = (grad_a_avg - grad_a_avg.min()) / (grad_a_avg.max() - grad_a_avg.min() + 1e-8)

        w_n_x = self.w_x(n_cls)  # b, t, 1
        w_a_x = self.w_x(a_cls)
        w_n_grad = self.w_grad(grad_n)
        w_a_grad = self.w_grad(grad_a)

        w_n_m = F.softmax(torch.cat([w_n_x, w_n_grad], dim=-1), dim=-1)
        w_a_m = F.softmax(torch.cat([w_a_x, w_a_grad], dim=-1), dim=-1)
        w_n_x, w_n_grad = torch.split(w_n_m, 1, dim=-1)
        w_a_x, w_a_grad = torch.split(w_a_m, 1, dim=-1)

        anomaly_score_n = w_n_x * n_bce + w_n_grad * n_score
        anomaly_score_a = w_a_x * a_bce + w_a_grad * a_score

        # anomaly_score_n = n_bce
        # anomaly_score_a = a_bce


        k = x_n.shape[1]//16 + 1
        anomaly_score_a_topk = torch.topk(anomaly_score_a, k, dim=1)[0]   # b, k

        loss_bce_n = self.bce(anomaly_score_n, torch.zeros_like(anomaly_score_n).to(self.device))
        loss_bce_a = self.bce(anomaly_score_a_topk, torch.ones_like(anomaly_score_a_topk).to(self.device))

        loss_bce = loss_bce_n + loss_bce_a

        smooth_loss_n, sparse_loss_n = self.score_constrain(n_bce, self.window_size_n)
        smooth_loss_a, sparse_loss_a = self.score_constrain(a_bce, self.window_size_a)

        smooth_loss = smooth_loss_n + smooth_loss_a
        sparse_loss = sparse_loss_n + sparse_loss_a

        return loss_bce, smooth_loss, sparse_loss
    
    def forward(self, visual, lengths, data_aug=False):
        b, t, d = visual.shape
        x = self.encode_video(torch.cat([visual], dim=-1), lengths)

        if self.flag == 'Train':
            N_visual, A_visual = visual[:b//2], visual[b//2:]
            N_x, A_x = x[:b//2], x[b//2:]
            N_l, A_l = lengths[:b//2], lengths[b//2:]
            
            sigma_0 = torch.zeros(N_visual.shape[0], device=visual.device, dtype=visual.dtype)

            if data_aug:
                split = b // 4
                real_N_v, aug_N_v = N_visual[:split], N_visual[split:]
                real_N_l, aug_N_l = N_l[:split], N_l[split:]
                real_A_v, aug_A_v = A_visual[:split], A_visual[split:]
                real_A_l, aug_A_l = A_l[:split], A_l[split:]
                real_N_x, aug_N_x = N_x[:split], N_x[split:]
                real_A_x, aug_A_x = A_x[:split], A_x[split:]
                sigma_0 = sigma_0[:split]
            else:
                real_N_v, real_A_v = N_visual, A_visual
                real_N_x, real_A_x = N_x, A_x
                real_N_l, real_A_l = N_l, A_l

            N_grad_r = self.N_scoreNet(real_N_v, sigma_0)
            A_grad_r = self.N_scoreNet(real_A_v, sigma_0)
            
            loss_b, smooth_loss, sparse_loss = self.bce_loss(real_N_x, N_grad_r, real_A_x, A_grad_r)
            loss_c = self.contrastive_loss(N_grad_r, A_grad_r)

            loss_b_samples = torch.tensor(0.0, device=visual.device)
            loss_c_samples = torch.tensor(0.0, device=visual.device)
            if data_aug:
                N_grad_a = self.N_scoreNet(aug_N_v, sigma_0)
                A_grad_a = self.N_scoreNet(aug_A_v, sigma_0)
                
                loss_b_samples, smooth_loss_aug, sparse_loss_aug = self.bce_loss(aug_N_x, N_grad_a, aug_A_x, A_grad_a)
                loss_c_samples = self.contrastive_loss(N_grad_a, A_grad_a)
                smooth_loss += smooth_loss_aug
                sparse_loss += sparse_loss_aug

            return loss_b, loss_c, loss_b_samples, loss_c_samples, smooth_loss, sparse_loss
        else:
            sigma_vec = torch.full((x.shape[0],), float(0), device=x.device)
            gradN_x = self.N_scoreNet(visual, sigma_vec)
            x_cls = torch.cat([x], dim=-1)

            score_avg = gradN_x.abs().mean(dim=-1).unsqueeze(-1)
            score_norm = (score_avg - score_avg.min()) / (score_avg.max() - score_avg.min() + 1e-8)
            bce_x = self.bce_classifier(x_cls)

            w_x = self.w_x(x_cls)
            w_grad = self.w_grad(gradN_x)
            w_m = F.softmax(torch.cat([w_x, w_grad], dim=-1), dim=-1)
            w_x, w_grad = torch.split(w_m, 1, dim=-1)
            anomaly_score = w_x * bce_x + w_grad * score_norm
            # anomaly_score = bce_x

            return anomaly_score

if __name__ == "__main__":
    try:
        from torchinfo import summary
    except ImportError:
        print("torchinfo not found. Please install it with: pip install torchinfo")
        exit(1)
    
    # Select the device
    device = torch.device("npu" if torch.npu.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Model configuration
    model_config = {
        'num_class': 14,  # Number of UCF-Crime classes
        'embed_dim': 512,  # CLIP embedding dimension
        'visual_length': 256,  # Video sequence length in frames
        'visual_width': 512,  # Visual feature dimension
        'visual_head': 1,  # Number of attention heads
        'visual_layers': 2,  # Number of Transformer layers
        'attn_window': 8,  # Attention window size
        'moe_num': 24, 
        'moe_topk_N': 1,
        'moe_topk_A': 2,
        'nums_anomaly': 13,
        'ssm_dim': 512,
        'num_sigmas': 10,
        'device': device
    }
    
    # Create the model
    model = ScoreNet(**model_config)
    model.to(device)
    
    # Create sample inputs
    batch_size = 2
    visual_input = torch.randn(batch_size, model_config['visual_length'], model_config['visual_width']).to(device)
    padding_mask = torch.zeros(batch_size, model_config['visual_length'], dtype=torch.bool).to(device)
    text_input = ["normal video", "anomaly video"]  # Sample text
    lengths = torch.tensor([256, 200]).to(device)  # Example sequence length
    
    print("=" * 80)
    print("CLIPVAD Model Summary")
    print("=" * 80)
    
    # Summarize the model with torchinfo
    # Use a wrapper because torchinfo cannot process strings directly
    class ModelWrapper(nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model
            
        def forward(self, visual, padding_mask, lengths):
            # Test with fixed text inputs
            text_input = ["normal video", "anomaly video"]
            return self.model(visual, padding_mask, text_input, lengths)
    
    wrapped_model = ModelWrapper(model)
    
    summary_str = summary(
        wrapped_model,
        input_data=[visual_input, padding_mask, lengths],
        verbose=2,
        depth=1,  # Set the summary depth (1 for the top level, 2 for two levels, etc.)
        col_names=["input_size", "output_size", "num_params", "kernel_size", "mult_adds"],
        col_width=20,
        row_settings=["var_names"]
    )
    