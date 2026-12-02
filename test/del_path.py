import os
import shutil
from datetime import datetime

base_dir = "save_checkpoints"
cutoff_date = datetime(2025, 8, 29)  # 删除这个日期之前的目录

for name in os.listdir(base_dir):
    path = os.path.join(base_dir, name)
    if not os.path.isdir(path):
        continue

    try:
        # 目录名形如 MOME-UCFCrime-2025-08-22-16-38-50
        date_str = "-".join(name.split("-")[2:5])  # 取 YYYY-MM-DD
        dir_date = datetime.strptime(date_str, "%Y-%m-%d")

        if dir_date < cutoff_date:
            print(f"删除: {path}")
            shutil.rmtree(path)  # 真正删除
    except Exception as e:
        print(f"跳过 {name}: {e}")
