import pandas as pd
import os

# Adjust the base path to the feature directory
base_path = "list/MSAD/sample_ovd9_list"
# CSV filename pattern, e.g., train_real_0.csv, train_real_1.csv
file_template = "msad_CLIP_generated_samples_{}_real_{}_ovd9.csv" 

all_dfs = []

for i in range(10):
    for s in ['normal', 'anomaly']:
        file_name = file_template.format(s, i)
        file_path = os.path.join(base_path, file_name)
        
        if os.path.exists(file_path):
            print(f"正在处理: {file_name}")
            # Read the CSV
            df = pd.read_csv(file_path)
            
            # Record the source batch in sigma_idx
            df['sigma_idx'] = i
            
            all_dfs.append(df)
        else:
            print(f"警告: 找不到文件 {file_path}")

# Concatenate all DataFrames
combined_df = pd.concat(all_dfs, ignore_index=True)

# Merge normal samples
file_path = 'list/MSAD/msad_CLIP_sample_real_full.csv'
new_data = pd.read_csv(file_path)
normal_data = new_data[new_data['label'] == 'Normal']
combined_df = pd.concat([combined_df, normal_data], ignore_index=True)

# Save the merged data
output_path = os.path.join(base_path, "combined_real_0_9.csv")
combined_df.to_csv(output_path, index=False)

print(f"合并完成！总样本数: {len(combined_df)}")
print(f"结果已保存至: {output_path}")

# Preview the first few rows
print(combined_df.head())