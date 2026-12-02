from datasets import load_dataset

# 异常事件关键词（英文小写），包括原始 + 扩展的与视频异常相关词
EVENT_KEYWORDS = [
    "abuse", "arrest", "arson", "assault", "burglary", "explosion",
    "fighting", "roadaccidents", "road accident", "robbery", "shooting",
    "shoplifting", "stealing", "vandalism", "abnormal", "riot", "car accident",
    # 扩展
    "fire", "flood", "earthquake", "storm", "hurricane", "landslide", "accident", "collision",
    "attack", "fight", "combat", "violence", "riot", "protest", "clash", "stabbing",
    "crash", "car crash", "traffic jam", "traffic accident", "overturned", "pileup",
    "theft", "looting", "break-in",
    "emergency", "panic", "chaos", "disaster", "abnormal behavior",
    "running", "falling", "pushing", "stampede", "tripping", "crowd panic"
]

def contains_event(text: str) -> bool:
    """判断文本是否包含异常事件关键词"""
    text_lower = text.lower()
    return any(kw in text_lower for kw in EVENT_KEYWORDS)

def save_event_captions(max_samples=100000, output_file="event_captions.txt"):
    """
    从 LAION-2B-en 流式读取 caption，提取与视频异常相关的文本
    max_samples: 保存的最大数量
    """
    # 流式加载数据集，避免一次性占用过多内存
    ds = load_dataset("laion/relaion2B-en-research", split="train", streaming=True, use_auth_token=True)

    with open(output_file, "w", encoding="utf-8") as f:
        count = 0
        for sample in ds:
            caption = sample["TEXT"]
            if caption and contains_event(caption):
                # 去掉换行符，写入文件
                f.write(caption.replace("\n", " ") + "\n")
                count += 1

                if count % 1000 == 0:
                    print(f"已保存 {count} 条 caption...")
                
                if count >= max_samples:
                    break
        print(f"✅ 完成，共保存 {count} 条 caption 到 {output_file}")

if __name__ == "__main__":
    # 可根据需要修改 max_samples
    save_event_captions(max_samples=50000)
