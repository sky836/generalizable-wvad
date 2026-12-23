import numpy as np
import cv2


path = "/mnt/f/datasets/ShanghaiTech_Campus/ShanghaiTech_Campus/testing/testing/test_frame_mask/01_0014.npy"
test_frame_mask = np.load(path)

path = "/mnt/f/datasets/ShanghaiTech_Campus/ShanghaiTech_Campus/testing/testing/test_pixel_mask/01_0014.npy"
test_pixel_mask = np.load(path)

# Expect test_pixel_mask to have shape (L, H, W)
L, H, W = test_pixel_mask.shape

# Target dimensions
target_size = (340, 256)

# Allocate the resized mask array
resized_masks = np.zeros((L, target_size[1], target_size[0]), dtype=np.uint8)

for i in range(L):
    resized_masks[i] = cv2.resize(
        test_pixel_mask[i],
        dsize=target_size,
        interpolation=cv2.INTER_NEAREST  # Preserve discrete labels during resizing
    )


print(0)

