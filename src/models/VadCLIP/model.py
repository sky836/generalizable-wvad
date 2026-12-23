import os
import sys
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

from collections import OrderedDict

import numpy as np
import torch
import torch_npu

import torch
import torch.nn.functional as F
from torch import nn
from clip import clip
from utils.layers import GraphConvolution, DistanceAdj

class LayerNorm(nn.LayerNorm):

    def forward(self, x: torch.Tensor):
        orig_type = x.dtype
        ret = super().forward(x.type(torch.float32))
        return ret.type(orig_type)


class QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor):
        return x * torch.sigmoid(1.702 * x)


class ResidualAttentionBlock(nn.Module):
    def __init__(self, d_model: int, n_head: int, attn_mask: torch.Tensor = None):
        super().__init__()

        self.attn = nn.MultiheadAttention(d_model, n_head)
        self.ln_1 = LayerNorm(d_model)
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(d_model, d_model * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(d_model * 4, d_model))
        ]))
        self.ln_2 = LayerNorm(d_model)
        self.attn_mask = attn_mask

    def attention(self, x: torch.Tensor, padding_mask: torch.Tensor):
        padding_mask = padding_mask.to(dtype=bool, device=x.device) if padding_mask is not None else None
        self.attn_mask = self.attn_mask.to(device=x.device) if self.attn_mask is not None else None
        return self.attn(x, x, x, need_weights=False, key_padding_mask=padding_mask, attn_mask=self.attn_mask)[0]

    def forward(self, x):
        x, padding_mask = x
        x = x + self.attention(self.ln_1(x), padding_mask)
        x = x + self.mlp(self.ln_2(x))
        return (x, padding_mask)


class Transformer(nn.Module):
    def __init__(self, width: int, layers: int, heads: int, attn_mask: torch.Tensor = None):
        super().__init__()
        self.width = width
        self.layers = layers
        self.resblocks = nn.Sequential(*[ResidualAttentionBlock(width, heads, attn_mask) for _ in range(layers)])

    def forward(self, x: torch.Tensor):
        return self.resblocks(x)

def CLASM(logits, labels, lengths, device):
    instance_logits = torch.zeros(0).to(device)
    labels = labels / torch.sum(labels, dim=1, keepdim=True)
    labels = labels.to(device)

    for i in range(logits.shape[0]):
        tmp, _ = torch.topk(logits[i, 0:lengths[i]], k=int(lengths[i] / 16 + 1), largest=True, dim=0)
        instance_logits = torch.cat([instance_logits, torch.mean(tmp, 0, keepdim=True)], dim=0)

    milloss = -torch.mean(torch.sum(labels * F.log_softmax(instance_logits, dim=1), dim=1), dim=0)
    return milloss

def CLAS2(logits, labels, lengths, device):
    instance_logits = torch.zeros(0).to(device)
    labels = 1 - labels[:, 0].reshape(labels.shape[0])
    labels = labels.to(device)
    logits = torch.sigmoid(logits).reshape(logits.shape[0], logits.shape[1])

    for i in range(logits.shape[0]):
        tmp, _ = torch.topk(logits[i, 0:lengths[i]], k=int(lengths[i] / 16 + 1), largest=True)
        tmp = torch.mean(tmp).view(1)
        instance_logits = torch.cat([instance_logits, tmp], dim=0)

    clsloss = F.binary_cross_entropy(instance_logits, labels)
    return clsloss

class vadclip(nn.Module):
    def __init__(self, args):
        super().__init__()
        visual_width = args.visual_width
        device = f'npu:{args.device}'
        self.num_class = args.nums_anomaly
        self.visual_length = args.visual_length
        self.visual_width = args.visual_width
        self.embed_dim = args.embed_dim
        self.attn_window = args.attn_window
        self.prompt_prefix = args.prompt_prefix
        self.prompt_postfix = args.prompt_postfix
        self.device = device
        self.prompt_text = args.prompt_text

        self.temporal = Transformer(
            width=visual_width,
            layers=args.visual_layers,
            heads=args.visual_head,
            attn_mask=self.build_attention_mask(self.attn_window)
        )

        width = int(visual_width / 2)
        self.gc1 = GraphConvolution(visual_width, width, residual=True)
        self.gc2 = GraphConvolution(width, width, residual=True)
        self.gc3 = GraphConvolution(visual_width, width, residual=True)
        self.gc4 = GraphConvolution(width, width, residual=True)
        self.disAdj = DistanceAdj(device)
        self.linear = nn.Linear(visual_width, visual_width)
        self.gelu = QuickGELU()

        self.mlp1 = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(visual_width, visual_width * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(visual_width * 4, visual_width))
        ]))
        self.mlp2 = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(visual_width, visual_width * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(visual_width * 4, visual_width))
        ]))
        self.classifier = nn.Linear(visual_width, 1)

        self.clipmodel, _ = clip.load("ViT-B/16", device)
        for clip_param in self.clipmodel.parameters():
            clip_param.requires_grad = False

        self.frame_position_embeddings = nn.Embedding(args.visual_length, args.visual_width)
        self.text_prompt_embeddings = nn.Embedding(77, self.embed_dim)

        self.initialize_parameters()

    def initialize_parameters(self):
        nn.init.normal_(self.text_prompt_embeddings.weight, std=0.01)
        nn.init.normal_(self.frame_position_embeddings.weight, std=0.01)

    def build_attention_mask(self, attn_window):
        # lazily create causal attention mask, with full attention between the vision tokens
        # pytorch uses additive attention mask; fill with -inf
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
        position_ids = torch.arange(self.visual_length, device=self.device)
        position_ids = position_ids.unsqueeze(0).expand(images.shape[0], -1)
        frame_position_embeddings = self.frame_position_embeddings(position_ids)
        frame_position_embeddings = frame_position_embeddings.permute(1, 0, 2)
        images = images.permute(1, 0, 2) + frame_position_embeddings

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

    def encode_textprompt(self, text):
        word_tokens = clip.tokenize(text).to(self.device)
        word_embedding = self.clipmodel.encode_token(word_tokens)
        text_embeddings = self.text_prompt_embeddings(torch.arange(77).to(self.device)).unsqueeze(0).repeat([len(text), 1, 1])
        text_tokens = torch.zeros(len(text), 77).to(self.device)

        for i in range(len(text)):
            ind = torch.argmax(word_tokens[i], -1)  # Position of [EOS], the last valid token
            text_embeddings[i, 0] = word_embedding[i, 0]  # Keep the first token [SOS]
            text_embeddings[i, self.prompt_prefix + 1: self.prompt_prefix + ind] = word_embedding[i, 1: ind]
            text_embeddings[i, self.prompt_prefix + ind + self.prompt_postfix] = word_embedding[i, ind]
            text_tokens[i, self.prompt_prefix + ind + self.prompt_postfix] = word_tokens[i, ind]

        text_features = self.clipmodel.encode_text(text_embeddings, text_tokens)

        return text_features

    def forward(self, visual, lengths):
        visual_features = self.encode_video(visual, lengths)
        logits1 = self.classifier(visual_features + self.mlp2(visual_features))

        if self.prompt_text != None:
            text_features_ori = self.encode_textprompt(self.prompt_text)

            text_features = text_features_ori
            logits_attn = logits1.permute(0, 2, 1)
            visual_attn = logits_attn @ visual_features
            visual_attn = visual_attn / visual_attn.norm(dim=-1, keepdim=True)
            visual_attn = visual_attn.expand(visual_attn.shape[0], text_features_ori.shape[0], visual_attn.shape[2])
            text_features = text_features_ori.unsqueeze(0)
            text_features = text_features.expand(visual_attn.shape[0], text_features.shape[1], text_features.shape[2])
            text_features = text_features + visual_attn
            text_features = text_features + self.mlp1(text_features)

            visual_features_norm = visual_features / visual_features.norm(dim=-1, keepdim=True)
            text_features_norm = text_features / text_features.norm(dim=-1, keepdim=True)
            text_features_norm = text_features_norm.permute(0, 2, 1)
            logits2 = visual_features_norm @ text_features_norm.type(visual_features_norm.dtype) / 0.07

            return text_features_ori, logits1, logits2, visual_features
        else:
            return logits1
        
    def forward_loss(self, visual, text_labels, feat_lengths):
        bs = visual.shape[0]
        if self.prompt_text == None:
            nlabel = torch.tensor([[1., 0.]]).repeat(bs//2, 1)
            alabel = torch.tensor([[0., 1.]]).repeat(bs//2, 1)
            text_labels = torch.cat([nlabel, alabel], dim=0).to(self.device)
            logits1 = self.forward(visual, feat_lengths)
            loss1 = CLAS2(logits1, text_labels, feat_lengths, self.device)  # Binary anomaly detection loss
            return loss1
        
        text_features, logits1, logits2, visual_features = self.forward(visual, feat_lengths)
        #loss1
        loss1 = CLAS2(logits1, text_labels, feat_lengths, self.device)  # Binary anomaly detection loss
        #loss2
        loss2 = CLASM(logits2, text_labels, feat_lengths, self.device)  # Multiclass classification loss
        #loss3
        loss3 = torch.zeros(1).to(self.device)
        text_feature_normal = text_features[0] / text_features[0].norm(dim=-1, keepdim=True)
        for j in range(1, text_features.shape[0]):
            text_feature_abr = text_features[j] / text_features[j].norm(dim=-1, keepdim=True)
            loss3 += torch.abs(text_feature_normal @ text_feature_abr)
        loss3 = loss3 / 13 * 1e-1  # Contrastive loss separates normal and anomalous text features

        loss = loss1 + loss2 + loss3

        return loss

    def forward_test(self, visual, lengths):
        visual_features = self.encode_video(visual, lengths)
        logits1 = self.classifier(visual_features + self.mlp2(visual_features))

        if self.prompt_text != None:
            text_features_ori = self.encode_textprompt(self.prompt_text)

            text_features = text_features_ori
            logits_attn = logits1.permute(0, 2, 1)
            visual_attn = logits_attn @ visual_features
            visual_attn = visual_attn / visual_attn.norm(dim=-1, keepdim=True)
            visual_attn = visual_attn.expand(visual_attn.shape[0], text_features_ori.shape[0], visual_attn.shape[2])
            text_features = text_features_ori.unsqueeze(0)
            text_features = text_features.expand(visual_attn.shape[0], text_features.shape[1], text_features.shape[2])
            text_features = text_features + visual_attn
            text_features = text_features + self.mlp1(text_features)

            visual_features_norm = visual_features / visual_features.norm(dim=-1, keepdim=True)
            text_features_norm = text_features / text_features.norm(dim=-1, keepdim=True)
            text_features_norm = text_features_norm.permute(0, 2, 1)
            logits2 = visual_features_norm @ text_features_norm.type(visual_features_norm.dtype) / 0.07

            return logits1, logits2
        else:
            return logits1, logits1


if __name__ == "__main__":
    try:
        from torchinfo import summary
    except ImportError:
        print("torchinfo not found. Please install it with: pip install torchinfo")
        exit(1)
    
    # Select the device
    device = torch.device("npu:" if torch.npu.is_available() else "cpu")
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
        'prompt_prefix': 10,  # Prompt prefix length
        'prompt_postfix': 10,  # Prompt suffix length
        'device': device
    }
    
    # Create the model
    model = CLIPVAD(**model_config)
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
    