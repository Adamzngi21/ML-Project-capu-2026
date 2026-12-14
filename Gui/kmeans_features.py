"""Exact 1,956-dim feature extractor from Kmeans_clustring_on_TF_flowers_V2.ipynb.

Kept inside Gui/ so the original notebook/code folders remain untouched.
"""
import cv2
import numpy as np
from skimage.feature import hog

KMEANS_IMG_SIZE = 128


def extract_hsv_histogram(image: np.ndarray) -> np.ndarray:
    image_u8 = (image * 255).astype(np.uint8)
    hsv = cv2.cvtColor(image_u8, cv2.COLOR_RGB2HSV)

    hist_features = []
    for channel, hist_range in enumerate([(0, 180), (0, 256), (0, 256)]):
        hist = cv2.calcHist([hsv], [channel], None, [32], list(hist_range))
        hist = cv2.normalize(hist, hist, norm_type=cv2.NORM_L1)
        hist_features.extend(hist.flatten())

    return np.array(hist_features, dtype=np.float32)


def extract_center_histogram(image: np.ndarray) -> np.ndarray:
    h, w, _ = image.shape
    center = image[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]
    return extract_hsv_histogram(center)


def extract_hog_features(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image.astype(np.float32), cv2.COLOR_RGB2GRAY)
    return hog(
        gray,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        feature_vector=True,
    )


def extract_kmeans_features(image: np.ndarray) -> np.ndarray:
    """Extract 1,956 features (96 full HSV + 96 center HSV + 1,764 HOG) for one 128x128x3 [0,1] image."""
    full_hist = extract_hsv_histogram(image)
    center_hist = extract_center_histogram(image)
    hog_features = extract_hog_features(image)
    return np.concatenate([full_hist, center_hist, hog_features]).astype(np.float32)
