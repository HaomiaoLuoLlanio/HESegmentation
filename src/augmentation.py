import os 
import sys
import cv2
import shutil

import tifffile
from matplotlib import pyplot as plt


def get_image_size(image_path):
    img = cv2.imread(image_path)
    height, width, _ = img.shape
    return width, height

def augment_image(image_dir, output_dir, kernel_size=(7, 7)): 
    # add blur image to the augmentation list
    # Load the image from tif file
    img_idx = os.path.basename(image_dir)
    image_path = os.path.join(image_dir, img_idx + '-img.tif')

    img = tifffile.imread(image_path)

    # Apply Gaussian Blur
    img = cv2.GaussianBlur(img, kernel_size, 3)

    # Save the augmented image
    os.makedirs(os.path.join(output_dir, img_idx), exist_ok=True)
    base_name = os.path.basename(image_path)
    output_path = os.path.join(output_dir, img_idx, base_name)
    tifffile.imwrite(output_path, img)
    # Copy the masks to the output directory
    instancemask = img_idx + '-instancemask.tif'
    mask = img_idx + '-mask.tif'
    shutil.copy2(os.path.join(os.path.dirname(image_path), instancemask), \
                os.path.join(output_dir, img_idx, instancemask))
    shutil.copy2(os.path.join(os.path.dirname(image_path), mask), \
                os.path.join(output_dir, img_idx, mask))


def apply_clahe(image, clip_limit=2.0, tile_grid_size=(8, 8)):

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    # Check if the image is grayscale or color
    if len(image.shape) == 2:  # Grayscale image
        enhanced_image = clahe.apply(image)
    elif len(image.shape) == 3:  # Color image
        # Convert to gray scale
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        enhanced_gray = clahe.apply(gray)
        # Convert back to RGB by stacking the enhanced gray image
        enhanced_image = cv2.cvtColor(enhanced_gray, cv2.COLOR_GRAY2RGB)
    else:
        raise ValueError("Unsupported image format")

    return enhanced_image


