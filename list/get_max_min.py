import pandas as pd
import numpy as np

train_list = 'list/UCF/ucf_CLIP_rgb_OVD.csv'
df = pd.read_csv(train_list)
df_n = df.loc[df['label'] == 'Normal']
df_n = df_n.reset_index()

df_a = df.loc[df['label'] != 'Normal']
df_a = df_a.reset_index()

D= 512
DTYPE = np.float32

global_min_n = np.full(D, fill_value=np.inf, dtype=DTYPE)
global_max_n = np.full(D, fill_value=-np.inf, dtype=DTYPE)
global_sum_n = np.zeros(D, dtype=DTYPE)
global_sq_sum_n = np.zeros(D, dtype=DTYPE)
global_count_n = 0  # Total number of time steps T
for index, row in df_n.iterrows():
    path = row['path']
    data = np.load(path)

    data = data.astype(DTYPE)

    current_min = np.min(data, axis=0)
    current_max = np.max(data, axis=0)

    global_sum_n += data.sum(axis=0)
    global_sq_sum_n += (data ** 2).sum(axis=0)
    global_count_n += data.shape[0] # Accumulate the element count

    global_min_n = np.minimum(global_min_n, current_min)
    global_max_n = np.maximum(global_max_n, current_max)

global_mean_n = global_sum_n / global_count_n
variance_n = (global_sq_sum_n / global_count_n) - (global_mean_n ** 2)
global_std_n = np.sqrt(np.maximum(0.0, variance_n))

global_min_a = np.full(D, fill_value=np.inf, dtype=DTYPE)
global_max_a = np.full(D, fill_value=-np.inf, dtype=DTYPE)
global_sum_a = np.zeros(D, dtype=DTYPE)
global_sq_sum_a = np.zeros(D, dtype=DTYPE)
global_count_a = 0  # Total number of time steps T
for index, row in df_a.iterrows():
    path = row['path']
    data = np.load(path)

    data = data.astype(DTYPE)

    current_min = np.min(data, axis=0)
    current_max = np.max(data, axis=0)

    global_sum_a += data.sum(axis=0)
    global_sq_sum_a += (data ** 2).sum(axis=0)
    global_count_a += data.shape[0] # Accumulate the element count

    global_min_a = np.minimum(global_min_a, current_min)
    global_max_a = np.maximum(global_max_a, current_max)

global_mean_a = global_sum_a / global_count_a
variance_a = (global_sq_sum_a / global_count_a) - (global_mean_a ** 2)
global_std_a = np.sqrt(np.maximum(0.0, variance_a))

print(f'normal max:{global_max_n}, normal min:{global_min_n}, normal mean:{global_mean_n}, normal std:{global_std_n}')
print(f'anomaly max:{global_max_a}, anomaly min:{global_min_a}, anomaly mean:{global_mean_a}, anomaly std:{global_std_a}')

min_n = np.zeros_like(global_min_n)
c = (global_min_n < 0)
min_n[c] = global_min_n[c]

min_a = np.zeros_like(global_min_a)
c = (global_min_a < 0)
min_a[c] = global_min_a[c]

np.save('train_max_n.npy', global_max_n)
np.save('train_min_n.npy', min_n)
np.save('train_max_a.npy', global_max_a)
np.save('train_min_a.npy', min_a)

