import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import torch_npu

from clip import clip
from utils.dataset import UCFDataset, XDDataset
from torch.utils.data import DataLoader
import argparse
import time
from collections import Counter

parser = argparse.ArgumentParser(description='filter anomaly text')
parser.add_argument('--visual-length', default=256, type=int)
parser.add_argument('--batch_size', default=1, type=int)
parser.add_argument('--ucf_train_list', default='list/UCF/ucf_CLIP_rgb.csv')
parser.add_argument('--xd_train_list', default='list/XD/xd_CLIP_rgb.csv')
parser.add_argument('--threshold', default=0.7, type=float, help="similarity threshold")
parser.add_argument('--min_count', default=100, type=int, help="minimum occurrence to keep")
parser.add_argument('--output_txt', default="filtered_anomaly_phrases.txt")
args = parser.parse_args()

# Dataset
UCF = UCFDataset(args.visual_length, args.ucf_train_list, True, None)
UCF_loader = DataLoader(UCF, batch_size=args.batch_size, shuffle=False)
XD = XDDataset(args.visual_length, args.xd_train_list, True, None)
XD_loader = DataLoader(XD, batch_size=args.batch_size, shuffle=False)
eps = 1e-6

# Read the text file
with open("src/getAnomalyText/AnomalyText.txt", "r", encoding="utf-8") as f:
    anomaly_text = f.read().splitlines()

# CLIP model
device = "npu:" if torch.npu.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/16", device)
model.eval()

# Extract text features
with torch.no_grad():
    text_tokens = clip.tokenize(anomaly_text).to(device)
    # text_features = model.encode_token(text_tokens)
    text_features = model.encode_text2(text_tokens)
    torch.save(text_features, 'text_features.pt')
    text_features = text_features / (text_features.norm(dim=-1, keepdim=True) + eps)

    text_features = text_features.half()  

# Frequency counter
counter = Counter()

begin_time = time.time()

# Iterate over UCF and XD video features
def process_loader(loader):
    with torch.no_grad():
        for batch in loader:
            # Video features [B, T, D]
            video_features = batch[0].to(device)  # (B, T, D)
            video_features = video_features.reshape(-1, args.visual_length, 512).half()
            # print(video_features.shape)
            B, T, D = video_features.shape
            video_features = video_features.view(-1, D)  # [B*T, D]
            video_features = video_features / (video_features.norm(dim=-1, keepdim=True) + eps)

            # Compute similarities [B*T, N_text]
            sim = (500 * video_features @ text_features.T).softmax(dim=-1)  # cosine similarity
            max_sim, idx = sim.topk(10, dim=1)  # Find the closest text match for each frame
            # print(sim.max())

            # Keep only matches above the threshold
            for i, s in zip(idx.tolist(), max_sim.tolist()):
                if s >= args.threshold:
                    phrase = anomaly_text[i]
                    counter[phrase] += 1

process_loader(UCF_loader)
process_loader(XD_loader)

# Select frequent text matches
filtered_phrases = [p for p, c in counter.items() if c >= args.min_count]

# Save to a text file
with open(args.output_txt, "w", encoding="utf-8") as f:
    for p in filtered_phrases:
        f.write(p + "\n")

print(f"筛选后文本数量: {len(filtered_phrases)}，已写入 {args.output_txt}")
print(time.time() - begin_time)
