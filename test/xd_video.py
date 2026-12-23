import os
import time
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com" 
os.environ["HF_HUB_HTTP_TIMEOUT"] = "300" 
os.environ["http_proxy"] = "" 
os.environ["https_proxy"] = ""
from huggingface_hub import snapshot_download


# --- Start the download ---
max_retries = 50
for i in range(max_retries):
    try:
        print(f"\n正在尝试第 {i+1} 次断点续传...")
        snapshot_download(
            repo_id="jherng/xd-violence",
            repo_type="dataset",
            allow_patterns="data/video/*",
            ignore_patterns=[
                "*Before.Sunset.2004__#01-14-30_01-16-51_label_A.mp4*"
            ],
            local_dir="xd-violence-videos",
            resume_download=False,   # Omit the Range header
            force_download=False,    # Skip existing MP4 files
            max_workers=1
        )
        print("\n恭喜！数据集下载完成。")
        break
    except Exception as e:
        print(f"当前尝试失败，报错: {e}")
        if "416" in str(e):
            print("检测到 Range 错误，正在尝试规避...")
        time.sleep(10)