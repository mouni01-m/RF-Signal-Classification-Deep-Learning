import pickle
import numpy as np

DATASET_PATH = "../dataset/RML2016.10a_dict.pkl"

with open(DATASET_PATH, "rb") as f:
    data = pickle.load(f, encoding="latin1")

print("Dataset Loaded Successfully!")
print("Number of Classes:", len(data))

mods = sorted(list(set([k[0] for k in data.keys()])))
snrs = sorted(list(set([k[1] for k in data.keys()])))

print("\nModulations:")
print(mods)

print("\nSNR Levels:")
print(snrs)

first_key = list(data.keys())[0]

print("\nFirst Key:")
print(first_key)

print("\nShape of First Sample:")
print(data[first_key].shape)