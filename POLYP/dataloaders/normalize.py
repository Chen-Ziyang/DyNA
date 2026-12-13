import numpy as np


def normalize_image(img_npy):
    img_npy /= img_npy.max(axis=(1, 2, 3), keepdims=True)
    mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
    mean = mean.reshape(1, -1, 1, 1)
    std = std.reshape(1, -1, 1, 1)
    img_npy = (img_npy - mean) / std
    return img_npy

