import matplotlib.pyplot as plt
import numpy as np

accuracy = [0.42,0.58,0.67,0.74,0.79,0.83,0.86]
epochs = list(range(1,8))

plt.plot(epochs, accuracy, marker='o')

plt.title("Training Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.show()