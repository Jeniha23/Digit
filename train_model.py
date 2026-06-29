import numpy as np
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Flatten,Dense
from tensorflow.keras.models import load_model
(x_train,y_train),(x_test,y_test)=mnist.load_data()
x_train=x_train/255.0
x_test=x_test/255.0

model=Sequential([Flatten(input_shape=(28,28)),
                  Dense(128,activation="relu"),
                  Dense(10,activation="sigmoid")])
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['Accuracy'])
model.fit(x_train, y_train, epochs=3)
loss,accuracy=model.evaluate(
    x_test,
    y_test
)
print("Accuracy:",accuracy)
prediction=model.predict(
    x_test[0:1]
)
predict_digit=np.argmax(prediction)
print(predict_digit)
print("predicted:",predict_digit)
print("actual:",y_test[0])
model.save("digit_model.h5")


