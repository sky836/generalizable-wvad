import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import torch_npu

from PIL import Image
from clip import clip


# Read the text file
with open("src/getAnomalyText/AnomalyText.txt", "r", encoding="utf-8") as f:
    anomaly_text = f.read().splitlines()

# CLIP model
device = "npu:" if torch.npu.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/16", device)
model.eval()

# Read a single image
image = preprocess(Image.open("abuse.jpg")).unsqueeze(0).to(device)
eps = 1e-6

with torch.no_grad():
    text_tokens = clip.tokenize(anomaly_text).to(device)
    # text_features = model.encode_token(text_tokens)
    text_features = model.encode_text2(text_tokens)
    text_features = text_features / (text_features.norm(dim=-1, keepdim=True) + eps)
    text_features = text_features

    image_features = model.encode_image(image)

image_features /= image_features.norm(dim=-1, keepdim=True)
similarity = (500 * image_features @ text_features.T).softmax(dim=-1)
# similarity = (100*image_features @ text_features.T)
values, indices = similarity[0].topk(5)

print("\nTop predictions:\n")
for value, index in zip(values, indices):
    print(f"{index}: {value.item():.2f}")









