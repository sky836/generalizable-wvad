import csv

# 输入输出文件名
input_file = 'list/ucf_CLIP_rgbtest.csv'
output_file = 'list/ucf_video_rgbtest.csv'

with open(input_file, 'r', newline='') as infile, open(output_file, 'w', newline='') as outfile:
    reader = csv.reader(infile)
    writer = csv.writer(outfile)
    header = next(reader, None)
    
    for row in reader:
        old_path, label = row
        # 提取类名（如 Abuse）和 clip 名（如 Abuse028_x264）
        parts = old_path.split('/')
        category = parts[-2]                  # Abuse
        filename = parts[-1].split('__')[0]   # Abuse028_x264
        new_path = f'/mnt/f/datasets/UCF_Crime/Frames/{category}/{filename}'
        writer.writerow([new_path])
