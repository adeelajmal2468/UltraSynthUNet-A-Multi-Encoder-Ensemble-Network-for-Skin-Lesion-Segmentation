import os
from PIL import Image
from HAM10000_combined_aug_load import X_train, y_train

# Visualize a few images with their masks from the training set
import numpy as np
import matplotlib.pyplot as plt

def visualize_images_with_masks(images, masks, num_samples=3):
    sample_indices = np.random.choice(len(images), num_samples, replace=False)

    for idx in sample_indices:
        image = images[idx]
        mask = masks[idx]

        # Display image
        plt.figure(figsize=(8, 4))

        plt.subplot(1, 2, 1)
        plt.imshow(image)
        plt.title('Image')
        plt.axis('off')

        # Display mask
        plt.subplot(1, 2, 2)
        plt.imshow(mask[:, :, 0], cmap='gray')  # Display the first channel (single-channel mask)
        plt.title('Mask')
        plt.axis('off')

        plt.tight_layout()
        plt.show()

# Visualize a few images with their masks from the training set
visualize_images_with_masks(X_train, y_train, num_samples=3)