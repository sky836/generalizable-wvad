import os
import sys
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

import torch

from src.clip import clip

path = 'list/UCF/class_ucf.txt'
with open(path, "r") as f:
    class_names = [line.strip() for line in f if line.strip()]
texts = [f"a video of {c.replace('_', ' ')}" for c in class_names]
device = "cuda:{0}".format(0) if torch.cuda.is_available() else "cpu"
clipmodel, _ = clip.load("ViT-B/16", device)

word_tokens = clip.tokenize(texts).to(device)
word_embedding = clipmodel.encode_token(word_tokens)
text_features = clipmodel.encode_text(word_embedding,word_tokens)




