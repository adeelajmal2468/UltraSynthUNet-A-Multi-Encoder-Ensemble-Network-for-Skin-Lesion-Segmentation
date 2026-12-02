import os
import random
import shutil

# Define paths to the original dataset for images and masks
images_dir = r"E:\HAM10000_seg\Augmented Images\Images"
masks_dir = r"E:\HAM10000_seg\Augmented Images\Masks"
train_dir = r"E:\HAM10000_seg\train"
val_dir = r"E:\HAM10000_seg\validation"
test_dir = r"E:\HAM10000_seg\test"

# Create directories for train, validation, and test sets
os.makedirs(train_dir, exist_ok=True)
os.makedirs(val_dir, exist_ok=True)
os.makedirs(test_dir, exist_ok=True)

# Define the labels for the classes
classes = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
label_map = {c: i for i, c in enumerate(classes)}

# Split the data into train, validation, and test sets
for c in classes:
    images_source_dir = os.path.join(images_dir, c)
    masks_source_dir = os.path.join(masks_dir, c)
    
    images = os.listdir(images_source_dir)
    random.shuffle(images)
    
    train_split = int(0.7 * len(images))
    val_split = int(0.2 * len(images))
    
    train_images = images[:train_split]
    val_images = images[train_split:train_split + val_split]
    test_images = images[train_split + val_split:]
    
    # Copy images and masks to their corresponding directories for training, validation, and test sets
    for image in train_images:
        src_image_path = os.path.join(images_source_dir, image)
        dst_image_path = os.path.join(train_dir, str(label_map[c]), 'Images', image)
        os.makedirs(os.path.dirname(dst_image_path), exist_ok=True)
        shutil.copy(src_image_path, dst_image_path)
        
        # Copy corresponding mask
        src_mask_path = os.path.join(masks_source_dir, image.split('.')[0] + '.png')  # Adjust mask filename
        dst_mask_path = os.path.join(train_dir, str(label_map[c]), 'Masks', image.split('.')[0] + '.png')
        os.makedirs(os.path.dirname(dst_mask_path), exist_ok=True)
        shutil.copy(src_mask_path, dst_mask_path)
    
    for image in val_images:
        src_image_path = os.path.join(images_source_dir, image)
        dst_image_path = os.path.join(val_dir, str(label_map[c]), 'Images', image)
        os.makedirs(os.path.dirname(dst_image_path), exist_ok=True)
        shutil.copy(src_image_path, dst_image_path)
        
        # Copy corresponding mask
        src_mask_path = os.path.join(masks_source_dir, image.split('.')[0] + '.png')  # Adjust mask filename
        dst_mask_path = os.path.join(val_dir, str(label_map[c]), 'Masks', image.split('.')[0] + '.png')
        os.makedirs(os.path.dirname(dst_mask_path), exist_ok=True)
        shutil.copy(src_mask_path, dst_mask_path)

    for image in test_images:
        src_image_path = os.path.join(images_source_dir, image)
        dst_image_path = os.path.join(test_dir, str(label_map[c]), 'Images', image)
        os.makedirs(os.path.dirname(dst_image_path), exist_ok=True)
        shutil.copy(src_image_path, dst_image_path)

        # Copy corresponding mask for test set
        src_mask_path = os.path.join(masks_source_dir, image.split('.')[0] + '.png')  # Adjust mask filename
        dst_mask_path = os.path.join(test_dir, str(label_map[c]), 'Masks', image.split('.')[0] + '.png')
        os.makedirs(os.path.dirname(dst_mask_path), exist_ok=True)
        shutil.copy(src_mask_path, dst_mask_path)

# Print the number of images for each class in train, validation, and test sets
for dataset in [train_dir, val_dir, test_dir]:
    for c in classes:
        images_count = len(os.listdir(os.path.join(dataset, str(label_map[c]), 'Images')))
        masks_count = len(os.listdir(os.path.join(dataset, str(label_map[c]), 'Masks')))
        print(f"Dataset: {dataset}, Class: {c}, Images: {images_count}, Masks: {masks_count}")