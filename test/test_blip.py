import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_DISABLE_XET"] = "1"

import torch

from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration
# ====== Limit threads to avoid OpenBLAS warnings ======
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
# ======================================================

device = "cuda"   # A CPU is usually sufficient for BLIP

# 1. Load the processor and model
processor = BlipProcessor.from_pretrained(
    "Salesforce/blip-image-captioning-base"
)
model = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-base"
).to(device)

model.eval()

# 2. Read the image
image = Image.open("abuse_001_2.jpg").convert("RGB")

# 3. Preprocess the image
inputs = processor(
    images=image,
    return_tensors="pt"
).to(device)

# 4. Generate a caption
with torch.no_grad():
    out = model.generate(
        **inputs,
        max_length=30,
        num_beams=5
    )

# 5. Decode the caption
caption = processor.decode(out[0], skip_special_tokens=True)

print("Caption:", caption)
