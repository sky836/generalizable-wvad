from datasets import load_dataset

# Lowercase English keywords for anomalous video events, including additional terms
EVENT_KEYWORDS = [
    "abuse", "arrest", "arson", "assault", "burglary", "explosion",
    "fighting", "roadaccidents", "road accident", "robbery", "shooting",
    "shoplifting", "stealing", "vandalism", "abnormal", "riot", "car accident",
    # Additional terms
    "fire", "flood", "earthquake", "storm", "hurricane", "landslide", "accident", "collision",
    "attack", "fight", "combat", "violence", "riot", "protest", "clash", "stabbing",
    "crash", "car crash", "traffic jam", "traffic accident", "overturned", "pileup",
    "theft", "looting", "break-in",
    "emergency", "panic", "chaos", "disaster", "abnormal behavior",
    "running", "falling", "pushing", "stampede", "tripping", "crowd panic"
]

def contains_event(text: str) -> bool:
    """Check whether the text contains any anomaly keywords."""
    text_lower = text.lower()
    return any(kw in text_lower for kw in EVENT_KEYWORDS)

def save_event_captions(max_samples=100000, output_file="event_captions.txt"):
    """
    Stream captions from LAION-2B-en and select those related to video anomalies.
    max_samples: Maximum number of captions to save.
    """
    # Stream the dataset to limit memory use
    ds = load_dataset("laion/relaion2B-en-research", split="train", streaming=True, use_auth_token=True)

    with open(output_file, "w", encoding="utf-8") as f:
        count = 0
        for sample in ds:
            caption = sample["TEXT"]
            if caption and contains_event(caption):
                # Remove line breaks before writing to the file
                f.write(caption.replace("\n", " ") + "\n")
                count += 1

                if count % 1000 == 0:
                    print(f"已保存 {count} 条 caption...")
                
                if count >= max_samples:
                    break
        print(f"✅ 完成，共保存 {count} 条 caption 到 {output_file}")

if __name__ == "__main__":
    # Adjust max_samples as needed
    save_event_captions(max_samples=50000)
