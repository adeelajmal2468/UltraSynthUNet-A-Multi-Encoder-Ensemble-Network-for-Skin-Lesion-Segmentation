import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import numpy as np
from PIL import Image, ImageOps

# Define directories
input_images_dir = r'E:\HAM10000_seg\Images\vasc'  # Directory containing images with .jpg extension
input_masks_dir = r'E:\HAM10000_seg\Masks\vasc'    # Directory containing masks with _segmentation.png extension
output_dir = r'E:\HAM10000_seg\Augmented Images\vasc'  # Directory where augmented images and masks will be saved

# ImageDataGenerator with augmentation configurations
data_generator = ImageDataGenerator(
    rotation_range=10,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
    rescale=1./255,  # Rescale factor
    fill_mode='nearest'  # Fill mode for newly created pixels
)

# Create output directory if it doesn't exist
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# Define the target size
target_width, target_height = 600,450

# Get a sorted list of image names
image_names = sorted([img_name for img_name in os.listdir(input_images_dir) if img_name.endswith(".jpg")])

# Generate augmented images and masks, and save them to the output directory
for img_name in image_names:
    img_path = os.path.join(input_images_dir, img_name)
    img = Image.open(img_path)
    
    # Convert to RGB (if grayscale)
    img = img.convert('RGB')
    
    # Load the corresponding mask
    mask_name = f'{os.path.splitext(img_name)[0]}_segmentation.png'
    mask_path = os.path.join(input_masks_dir, mask_name)
    mask = Image.open(mask_path)
    
    # Convert to RGB (if grayscale)
    mask = mask.convert('RGB')

    # Resize images and masks to the target size without distorting the aspect ratio
    img = img.resize((target_width, target_height))
    mask = mask.resize((target_width, target_height))

    # Apply multiple augmentations to the image and mask
    for i in range(48):  # Number of augmented images per original image
        # Convert to NumPy arrays
        img_array = np.array(img)
        img_array = img_array.astype('float32') / 255.  # Normalize pixel values between 0 and 1

        mask_array = np.array(mask)
        mask_array = mask_array.astype('float32') / 255.  # Normalize pixel values between 0 and 1

        # Combine the image and mask for augmentation
        combined_array = np.concatenate([img_array, mask_array], axis=-1)

        # Apply augmentation transformations to the combined image and mask
        augmented_combined_array = data_generator.random_transform(combined_array)

        # Split the augmented array back into image and mask
        augmented_img_array = augmented_combined_array[:, :, :3]
        augmented_mask_array = augmented_combined_array[:, :, 3:]

        # Convert back to Pillow Image format
        augmented_img = Image.fromarray((augmented_img_array * 255).astype('uint8')).convert('RGB')
        augmented_mask = Image.fromarray((augmented_mask_array * 255).astype('uint8')).convert('RGB')

        # Save augmented image and mask
        img_name_without_extension = os.path.splitext(img_name)[0]
        augmented_img.save(os.path.join(output_dir, f'{img_name_without_extension}_aug_{i}.jpg'))
        augmented_mask.save(os.path.join(output_dir, f'{img_name_without_extension}_mask_aug_{i}.png'))

print("Augmentation complete.")