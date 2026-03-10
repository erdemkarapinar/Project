import cv2 
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam

(x_train, y_train), (x_test, y_test) = mnist.load_data()
print(f"x_train shape: {x_train.shape}")
print(f"y_train shape: {y_train.shape}")


def preprocess_image(img):
    img_eq = cv2.equalizeHist(img)
    img_blur = cv2.GaussianBlur(img_eq, (5,5), 0)
    img_edges = cv2.Canny(img_blur, 50, 150)
    features = img_edges.flatten()/255.0
    return features
num_train = 10000
num_test = 2000
x_train = np.array([preprocess_image(img) for img in x_train[:num_train]])
y_train_sub = y_train[:num_train]
x_test = np.array([preprocess_image(img) for img in x_test[:num_test]])
y_test_sub = y_test[:num_test]

model = Sequential([
    Dense(128, activation="relu", input_shape = (784,)),
    Dropout(0.5),
    Dense(64, activation = "relu"),
    Dense(10, activation="softmax")
])

model.compile(
    optimizer = Adam(learning_rate = 0.001),
    loss = "sparse_categorical_crossentropy",
    metrics = ["accuracy"]
)
print(model.summary())

history = model.fit(
    x_train, y_train_sub,
    validation_data = (x_test, y_test_sub),
    epochs = 50,
    batch_size = 32,
    verbose = 2
)

test_loss, test_accuracy = model.evaluate(x_test, y_test_sub, verbose = 2)
print(f"Test loss: {test_loss: .4f}, Test accuracy: {test_accuracy:.4f}")
plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
plt.plot(history.history["loss"], label = "Training Loss")
plt.plot(history.history["val_loss"], label = "Validation Loss")
plt.title("Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.subplot(1,2,2)
plt.plot(history.history["accuracy"], label = "Training Accuracy")
plt.plot(history.history["val_accuracy"], label = "Validation Accuracy")
plt.title("Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()

plt.tight_layout()
plt.show()