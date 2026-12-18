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
plt.show(block=False)
plt.pause(0.1)
##------------------------------------------------------------------------------
# Split the data
from sklearn.model_selection import train_test_split
X_train,X_temp,y_train,y_temp = train_test_split(
    X,y,
    test_size = 0.3,
    random_state = 42,
    stratify = y
)
X_val,X_test,y_val,y_test = train_test_split(
    X_temp,y_temp,
    test_size = 0.50,
    random_state = 42,
    stratify = y_temp
)
print("training: ",X_train.shape,y_train.shape)
print("validation: ",X_val.shape,y_val.shape)
print("testing: ",X_test.shape,y_test.shape)


#inputs from the user 
num_hidden_layers = int(input("Enter number of hidden layers: "))
hidden_layers = []
for i in range(num_hidden_layers):
    neurons = int(input(f" Enter number of neurons in hidden layer {i+1}: "))
    hidden_layers.append(neurons)
activation_function = input("choose activation function(Sigmoid/Relu): ").strip().lower()
while activation_function not in ("sigmoid", "relu"):
    activation_function = input("Invalid. Type sigmoid or relu: ").strip().lower()
layer_sizes = [X_train.shape[1]] + hidden_layers + [len(class_names)]


# calculationg weights and biases
weights = []
biases = []
for i in range(len(layer_sizes)-1):
    fan_in = layer_sizes[i]
    fan_out = layer_sizes[i+1]

    if activation_function.lower() == "relu":
        W = np.random.randn(fan_in,fan_out) * np.sqrt(2 / fan_in)
    else:
        W = np.random.randn(fan_in,fan_out)* np.sqrt(2/(fan_in + fan_out))
    b = np.zeros((1,fan_out))
    weights.append(W)
    biases.append(b)


# functions
def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))

def relu(z):
    return np.maximum(0,z)

def apply_activation(z,activation_function):
    if activation_function.lower()=="relu":
        return relu(z)
    if activation_function.lower()=="sigmoid":
        return sigmoid(z)

def soft_max(z):
    exp_z = np.exp(z - np.max(z , axis=1 , keepdims=True))
    return exp_z/np.sum(exp_z, axis=1 , keepdims=True)


# forward propagation 
def forward_propagation(X , weights , biases , activation_function):

    A = X

    activations = [X]
    Z_values = []

    for i in range(len(weights) - 1):

        Z = np.dot(A , weights[i]) + biases[i]

        A = apply_activation(Z , activation_function)

        Z_values.append(Z)
        activations.append(A)

    Z = np.dot(A , weights[-1]) + biases[-1]

    A = soft_max(Z)

    Z_values.append(Z)
    activations.append(A)
    
    return activations , Z_values



def one_hot(y, num_classes):

    Y = np.zeros((y.shape[0], num_classes))
    Y[np.arange(y.shape[0]), y] = 1
    return Y


def calculate_loss(y_pred, y_true_onehot):
   
    eps = 1e-12                                 
    y_pred = np.clip(y_pred, eps, 1 - eps)
    m = y_true_onehot.shape[0]
    return -np.sum(y_true_onehot * np.log(y_pred)) / m


def activation_derivative(Z, A, activation_function):

    if activation_function.lower() == "relu":
        return (Z > 0).astype(float)
    if activation_function.lower() == "sigmoid":
        return A * (1 - A)
    raise ValueError("activation must be 'sigmoid' or 'relu'")


def backward(y_true_onehot, weights, activations, Z_values, activation_function):

    m = y_true_onehot.shape[0]
    L = len(weights)
    dW = [None] * L
    db = [None] * L

  
    dZ = (activations[-1] - y_true_onehot) / m

    for l in range(L - 1, -1, -1):
        dW[l] = activations[l].T @ dZ                
        db[l] = np.sum(dZ, axis=0, keepdims=True)
        if l > 0:
            dA = dZ @ weights[l].T                    
            dZ = dA * activation_derivative(Z_values[l - 1], activations[l],
                                            activation_function)
    return dW, db


def update_parameters(weights, biases, dW, db, learning_rate):
  
    for i in range(len(weights)):
        weights[i] -= learning_rate * dW[i]
        biases[i] -= learning_rate * db[i]
    return weights, biases

plt.show()#keep it at the end of the program ya gama3a