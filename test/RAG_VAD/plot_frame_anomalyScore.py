import pandas as pd
import matplotlib.pyplot as plt

def plot_anomaly_scores(csv_path, target_video_path):
    # 1. 加载数据
    df = pd.read_csv(csv_path)
    
    # 2. 筛选指定路径的视频数据
    video_data = df[df['path'] == target_video_path]
    
    if video_data.empty:
        print(f"未找到路径为 {target_video_path} 的数据，请检查输入。")
        return

    # 3. 按照帧索引排序
    video_data = video_data.sort_values(by='frame_index')
    
    # 4. 设置绘图
    plt.figure(figsize=(15, 6)) # 增加宽度，方便查看长视频
    
    # 定义要绘制的分数列名
    score_columns = [f'score_{i}' for i in range(10)]
    
    # 5. 循环绘制 10 条曲线
    # 修改点：将 frame_index 乘以 16 映射到实际帧位置
    actual_frames = video_data['frame_index'] * 16
    
    for col in score_columns:
        plt.plot(actual_frames, video_data[col], label=col, alpha=0.7, linewidth=1.5)
    
    # 6. 图表修饰
    video_name = target_video_path.split('/')[-1]
    plt.title(f"Anomaly Scores (Per 16 Frames): {video_name}", fontsize=14)
    plt.xlabel("Original Video Frame Index", fontsize=12) # 明确坐标含义
    plt.ylabel("Anomaly Score", fontsize=12)
    
    plt.ylim(-0.05, 1.05)
    plt.xlim(left=0) # 从第 0 帧开始显示
    plt.grid(True, linestyle='--', alpha=0.5)
    
    # 优化图例展示：每列显示 5 个，分两列排列，避免太长
    plt.legend(loc='upper left', bbox_to_anchor=(1, 1), ncol=1)
    
    plt.tight_layout()
    plt.savefig('test.jpg', dpi=300)
    print(f"图像已保存为 test.jpg，X轴区间：0 - {actual_frames.max()}")

def plot_anomaly_scores_aggregated(csv_path, target_video_id):
    df = pd.read_csv(csv_path)
    video_data = df[df['video_id'] == target_video_id]

    plt.figure(figsize=(15, 6))
    actual_frames = video_data['frame_index'] * 16
    plt.plot(actual_frames, video_data['frame_mean'], alpha=0.7, linewidth=1.5)

    plt.title(f"Anomaly Scores (Per 16 Frames): {target_video_id}", fontsize=14)
    plt.xlabel("Original Video Frame Index", fontsize=12) # 明确坐标含义
    plt.ylabel("Anomaly Score", fontsize=12)
    
    plt.ylim(-0.05, 1.05)
    plt.xlim(left=0) # 从第 0 帧开始显示
    plt.grid(True, linestyle='--', alpha=0.5)
    
    # 优化图例展示：每列显示 5 个，分两列排列，避免太长
    plt.legend(loc='upper left', bbox_to_anchor=(1, 1), ncol=1)
    
    plt.tight_layout()
    plt.savefig('test.jpg', dpi=300)
    print(f"图像已保存为 test.jpg，X轴区间：0 - {actual_frames.max()}")

# --- 使用示例 ---
csv_file = 'aggregated_video_scores.csv' 
target_path = 'Abuse003_x264'
plot_anomaly_scores_aggregated(csv_file, target_path)