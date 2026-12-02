import pandas as pd
import os

# 基础路径模板，根据你的实际存放位置修改
base_path = "list/MSAD/sample_ovd9_list"
# CSV 文件名模板，假设它们叫 train_real_0.csv, train_real_1.csv ...
file_template = "msad_CLIP_generated_samples_{}_real_{}_ovd9.csv" 

all_dfs = []

for i in range(10):
    for s in ['normal', 'anomaly']:
        file_name = file_template.format(s, i)
        file_path = os.path.join(base_path, file_name)
        
        if os.path.exists(file_path):
            print(f"正在处理: {file_name}")
            # 读取 CSV
            df = pd.read_csv(file_path)
            
            # 添加 sigma_idx 列，记录它来自哪一批数据
            df['sigma_idx'] = i
            
            all_dfs.append(df)
        else:
            print(f"警告: 找不到文件 {file_path}")

# 合并所有 DataFrame
combined_df = pd.concat(all_dfs, ignore_index=True)

# 合并Normal数据
file_path = 'list/MSAD/msad_CLIP_sample_real_full.csv'
new_data = pd.read_csv(file_path)
normal_data = new_data[new_data['label'] == 'Normal']
combined_df = pd.concat([combined_df, normal_data], ignore_index=True)

# 保存合并后的结果
output_path = os.path.join(base_path, "combined_real_0_9.csv")
combined_df.to_csv(output_path, index=False)

print(f"合并完成！总样本数: {len(combined_df)}")
print(f"结果已保存至: {output_path}")

# 查看前几行确认
print(combined_df.head())