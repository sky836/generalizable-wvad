import os
import shutil
import time
from huggingface_hub import snapshot_download

# --- Disable all proxy settings ---
os.environ.pop('http_proxy', None)
os.environ.pop('https_proxy', None)
os.environ.pop('all_proxy', None)
os.environ['no_proxy'] = '*'

# 1. Configure the environment
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_HTTP_TIMEOUT"] = "300"
TARGET_DIR = "./xd-violence-videos"

def clean_and_download():
    # --- Clean up stale locks and incomplete downloads ---
    print("正在扫描并清理损坏的下载碎片...")
    if os.path.exists(TARGET_DIR):
        for root, dirs, files in os.walk(TARGET_DIR):
            for file in files:
                # Remove .lock and .incomplete files and hidden checksum files
                if file.endswith(".lock") or file.endswith(".incomplete") or file.startswith(".huggingface"):
                    file_path = os.path.join(root, file)
                    try:
                        os.remove(file_path)
                        print(f"已清理碎片: {file}")
                    except:
                        pass
    
    # --- Start the download ---
    max_retries = 50
    for i in range(max_retries):
        try:
            print(f"\n正在尝试第 {i+1} 次断点续传...")
            snapshot_download(
                repo_id="jherng/xd-violence",
                repo_type="dataset",
                allow_patterns="data/video/*",
                local_dir=TARGET_DIR,
                max_workers=1, # Use one worker during recovery for stability
                # Disable explicit resumption to avoid HTTP 416 with versions that resume automatically
            )
            print("\n恭喜！数据集下载完成。")
            break
        except Exception as e:
            print(f"当前尝试失败，报错: {e}")
            if "416" in str(e):
                print("检测到 Range 错误，正在尝试规避...")
            time.sleep(10)

if __name__ == "__main__":
    clean_and_download()