# neural network
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sn 
from sklearn.metrics import confusion_matrix

# load data
(X_train, y_train), (X_test, y_test) = tf.keras.datasets.mnist.load_data()
# normalize
print(len(X_train))
print(len(X_test))

print(X_train[0].shape)
print(X_train[0])

plt.matshow(X_train[20000])
plt.show()

# normalize data
X_train = X_train / 255
X_test = X_test / 255

# Flatten images
X_train_flattened = X_train.reshape(len(X_train), 28*28)
X_test_flattened = X_test.reshape(len(X_test), 28*28)

print(X_train_flattened.shape)
print(X_train_flattened[0])

# neural network with no hidden layer
model = tf.keras.Sequential([
keras.layers.Dense(10,input_shape=(784,),activation='sigmoid')
])
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])
model.fit(X_train_flattened,y_train,epochs=5)
model.evaluate(X_test_flattened,y_test)

# prediction
y_predicted=model.predict(X_test_flattened)
print(np.argmax(y_predicted[0]))

plt.matshow(X_test[0])
plt.show()

# Confusion Matrix

y_predicted_labels = [np.argmax(i) for i in y_predicted]
cm = confusion_matrix(y_test, y_predicted_labels)

plt.figure(figsize = (10,7))
sn.heatmap(cm,annot=True,fmt='d')# annot->>annotaton
plt.xlabel('Predicted')
plt.ylabel('Truth')
plt.show()

# neural network hidden layer
model=keras.Sequential([
    keras.layers.Dense(100,input_shape=(784,),activation='relu'),
    keras.layers.Dense(10,activation='sigmoid')
])
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

model.fit(X_train_flattened,y_train,epochs=5)
model.evaluate(X_test_flattened,y_test)

# Using Flatten layer so that we don't have to call .reshape on input dataset

model = keras.Sequential([
    keras.layers.Flatten(input_shape=(28, 28)),
    keras.layers.Dense(100, activation='relu'),
    keras.layers.Dense(10, activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)
model.fit(X_train, y_train, epochs=5)

model.evaluate(X_test, y_test)

model.save("digit_model.h5")
print("Model saved successfully")