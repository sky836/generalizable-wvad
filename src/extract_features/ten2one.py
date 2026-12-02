import os

import numpy as np
from tqdm import tqdm


def ten2one(source,dst):
    features=os.listdir(source)
    for feature in tqdm(features):
        data=np.load(os.path.join(source,feature))
        for i in range(10):
            np.save("{}/{}_{}.npy".format(dst,feature.split(".npy")[0],i),data[i])

if __name__ == '__main__':
    source_dir = r"D:\datasets\UCF_Crime\UCF_ten"
    dst_dir = r"D:\datasets\UCF_Crime\UCF_one"
    os.makedirs(dst_dir, exist_ok=True)
    ten2one(source_dir, dst_dir)

    
