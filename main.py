import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path
 
dataset_path = Path("dataset/natural_images")

classes = sorted([folder for folder in dataset_path.iterdir() if folder.is_dir()])# get all classes
 
 
corrupted_images = []
for class_folder in classes:

    for image_path in class_folder.iterdir():

        if image_path.suffix.lower() in [".jpg", ".jpeg", ".png"]:

            try:
                img = Image.open(image_path)
                img.verify()

            except Exception:
                corrupted_images.append(image_path)
                 
 
#preprocessing
 
X = []
y = []

class_names=sorted([folder.name for folder in classes]) 
 #creat labels for each class
class_to_label = {   
    class_name: index
    for index, class_name in enumerate(class_names)
}
print("Class to label:", class_to_label)
 
for class_folder in classes:

    class_name = class_folder.name
    label = class_to_label[class_name]

    for image_path in class_folder.iterdir():

        if image_path.suffix.lower() in [".jpg", ".jpeg", ".png"] and image_path not in corrupted_images:

            img = Image.open(image_path).convert("RGB")
            img = img.resize((64, 64)) #resize to 64x64

            img_array = np.array(img) #to array
            normalized_array = img_array.astype(np.float32) / 255.0 #normalize to [0, 1]
            flattened_array = normalized_array.flatten() #flatten to 1D array
            X.append(flattened_array)
            y.append(label)

         
X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.int64)
unique_labels, counts = np.unique(y, return_counts=True)

print("\n========== DATASET SUMMARY ==========")

print("Dataset Name: Natural Images")
print("Total Images:", len(X))
print("Number of Classes:", len(class_names))

print("\nClass Distribution:")
for label, count in zip(unique_labels, counts):
    print(f"{class_names[label]:12}: {count}")

print("\n========== PREPROCESSING INFO ==========")

print("Image Size: 64 x 64")
print("Image Format: RGB")
print("Normalization: [0, 1]")
print("Flattening: Applied")
print("Input Features:", X.shape[1])

print("\n========== FINAL DATA ==========")

print("X Shape:", X.shape)
print("y Shape:", y.shape)
print("Data Type:", X.dtype)
print("Corrupted Images:", len(corrupted_images))

# Display one sample image from each class

plt.figure(figsize=(12, 6))

for i, class_name in enumerate(class_names):

    # Get the first image index belonging to this class
    image_index = np.where(y == i)[0][0]

    # Reshape image to its original dimensions
    sample_image = X[image_index].reshape(64, 64, 3)

    plt.subplot(2, 4, i + 1)
    plt.imshow(sample_image)
    plt.title(class_name)
    plt.axis("off")

plt.suptitle("Sample Images from Each Class")
plt.tight_layout()
plt.show()