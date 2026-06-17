import pickle
import numpy as np
from tensorflow.keras.models import load_model

model = load_model("../models/rf_classifier.h5")

with open("../dataset/RML2016.10a_dict.pkl", "rb") as f:
    data = pickle.load(f, encoding="latin1")

mods = sorted(list(set(k[0] for k in data.keys())))

sample = data[('BPSK',18)][0]

sample = sample.reshape(1,2,128)
sample = np.transpose(sample,(0,2,1))

prediction = model.predict(sample)

predicted_class = np.argmax(prediction)

print("Predicted Modulation:",mods[predicted_class])
print("Confidence:",np.max(prediction)*100,"%")