import numpy as np

path = r"D:\datasets\UCF_Crime\UCFClipFeatures\UCFClipFeatures\Abuse\Abuse001_x264__0.npy"
data = np.load(path)

path2 = r"D:\datasets\UCF_Crime\UCF_ten\Abuse\Abuse001_x264_clip_0.npy"
data2 = np.load(path2)

print(data)

