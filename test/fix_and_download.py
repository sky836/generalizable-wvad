import os
import shutil
import time
from huggingface_hub import snapshot_download

# --- 核心修复：彻底禁用所有可能的代理设置 ---
os.environ.pop('http_proxy', None)
os.environ.pop('https_proxy', None)
os.environ.pop('all_proxy', None)
os.environ['no_proxy'] = '*'

# 1. 基础环境配置
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_HTTP_TIMEOUT"] = "300"
TARGET_DIR = "./xd-violence-videos"

def clean_and_download():
    # --- 核心修复：清理所有损坏的锁文件和临时文件 ---
    print("正在扫描并清理损坏的下载碎片...")
    if os.path.exists(TARGET_DIR):
        for root, dirs, files in os.walk(TARGET_DIR):
            for file in files:
                # 删除所有 .lock, .incomplete 以及包含校验信息的隐藏文件
                if file.endswith(".lock") or file.endswith(".incomplete") or file.startswith(".huggingface"):
                    file_path = os.path.join(root, file)
                    try:
                        os.remove(file_path)
                        print(f"已清理碎片: {file}")
                    except:
                        pass
    
    # --- 开始下载 ---
    max_retries = 50
    for i in range(max_retries):
        try:
            print(f"\n正在尝试第 {i+1} 次断点续传...")
            snapshot_download(
                repo_id="jherng/xd-violence",
                repo_type="dataset",
                allow_patterns="data/video/*",
                local_dir=TARGET_DIR,
                max_workers=1, # 修复阶段建议设为 1，最稳健
                # 显式关闭 resume_download 参数（新版会自动处理，手动设为 True 反而可能触发 416）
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