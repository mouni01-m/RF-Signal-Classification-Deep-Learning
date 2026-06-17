import pickle
import matplotlib.pyplot as plt

with open("../dataset/RML2016.10a_dict.pkl", "rb") as f:
    data = pickle.load(f, encoding="latin1")

sample = data[('BPSK', 18)][0]

I = sample[0]
Q = sample[1]

plt.figure(figsize=(10,5))
plt.plot(I, label="I Component")
plt.plot(Q, label="Q Component")
plt.legend()
plt.title("BPSK Signal")
plt.xlabel("Sample")
plt.ylabel("Amplitude")
plt.show()