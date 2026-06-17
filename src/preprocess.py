import pickle
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical

with open("../dataset/RML2016.10a_dict.pkl", "rb") as f:
    data = pickle.load(f, encoding="latin1")

mods = sorted(list(set(k[0] for k in data.keys())))

X = []
Y = []

for mod in mods:
    for snr in sorted(list(set(k[1] for k in data.keys()))):
        if (mod, snr) in data:
            samples = data[(mod, snr)]

            for sample in samples:
                X.append(sample)
                Y.append(mod)

X = np.array(X)

label_map = {mod: i for i, mod in enumerate(mods)}

Y_num = np.array([label_map[label] for label in Y])

Y_cat = to_categorical(Y_num)

print("X Shape:", X.shape)
print("Y Shape:", Y_cat.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    Y_cat,
    test_size=0.2,
    random_state=42
)

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)

np.save("../dataset/X_train.npy", X_train)
np.save("../dataset/X_test.npy", X_test)
np.save("../dataset/y_train.npy", y_train)
np.save("../dataset/y_test.npy", y_test)

print("Dataset Saved Successfully!")