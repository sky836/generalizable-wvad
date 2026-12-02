import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_DISABLE_XET"] = "1"

import torch

from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration
# ======（推荐）限制线程，防止 OpenBLAS Warning ======
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
# ======================================================

device = "cuda"   # BLIP 一般 CPU 即可

# 1. 加载 processor 和模型
processor = BlipProcessor.from_pretrained(
    "Salesforce/blip-image-captioning-base"
)
model = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-base"
).to(device)

model.eval()

# 2. 读取图片
image = Image.open("abuse_001_2.jpg").convert("RGB")

# 3. 预处理
inputs = processor(
    images=image,
    return_tensors="pt"
).to(device)

# 4. 生成 caption
with torch.no_grad():
    out = model.generate(
        **inputs,
        max_length=30,
        num_beams=5
    )

# 5. 解码
caption = processor.decode(out[0], skip_special_tokens=True)

print("Caption:", caption)
