import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D
from tensorflow.keras.layers import MaxPooling1D
from tensorflow.keras.layers import BatchNormalization
from tensorflow.keras.layers import Dropout
from tensorflow.keras.layers import Flatten
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping

# Load Data
X_train = np.load("../dataset/X_train.npy")
X_test = np.load("../dataset/X_test.npy")

y_train = np.load("../dataset/y_train.npy")
y_test = np.load("../dataset/y_test.npy")

# Change shape from (samples,2,128) -> (samples,128,2)
X_train = np.transpose(X_train, (0, 2, 1))
X_test = np.transpose(X_test, (0, 2, 1))

print("Training Shape:", X_train.shape)
print("Testing Shape :", X_test.shape)

# CNN Model
model = Sequential()

model.add(
    Conv1D(
        filters=64,
        kernel_size=3,
        activation='relu',
        input_shape=(128, 2)
    )
)

model.add(BatchNormalization())
model.add(MaxPooling1D(pool_size=2))

model.add(
    Conv1D(
        filters=128,
        kernel_size=3,
        activation='relu'
    )
)

model.add(BatchNormalization())
model.add(MaxPooling1D(pool_size=2))

model.add(
    Conv1D(
        filters=256,
        kernel_size=3,
        activation='relu'
    )
)

model.add(MaxPooling1D(pool_size=2))

model.add(Flatten())

model.add(Dense(256, activation='relu'))
model.add(Dropout(0.5))

model.add(Dense(128, activation='relu'))

model.add(Dense(11, activation='softmax'))

# Compile
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=3,
    restore_best_weights=True
)

history = model.fit(
    X_train,
    y_train,
    epochs=15,
    batch_size=256,
    validation_split=0.2,
    callbacks=[early_stop]
)

# Evaluate
loss, acc = model.evaluate(
    X_test,
    y_test
)

print("\nTest Accuracy:", acc)

# Save Model
model.save("../models/rf_classifier.h5")

print("\nModel Saved Successfully!")