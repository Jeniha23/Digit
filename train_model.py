import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Flatten,Dense,Dropout
from tensorflow.keras.models import load_model
import os
import cv2

X_train=[]
y_train=[]

train_path="merge_dataset/merged_train"

for label in range(10):

    folder=os.path.join(train_path,str(label))

    for file in os.listdir(folder):

        img=cv2.imread(
            os.path.join(folder,file),
            cv2.IMREAD_GRAYSCALE
        )

        img=img/255.0

        X_train.append(img)
        y_train.append(label)

X_train=np.array(X_train)
y_train=np.array(y_train)

X_test = []
y_test = []

test_path = "merge_dataset/merged_test"

for label in range(10):

    folder = os.path.join(test_path, str(label))

    for file in os.listdir(folder):

        img = cv2.imread(
            os.path.join(folder, file),
            cv2.IMREAD_GRAYSCALE
        )

        img = img / 255.0

        X_test.append(img)
        y_test.append(label)

X_test = np.array(X_test)
y_test = np.array(y_test)

model=Sequential([Flatten(input_shape=(28,28)),
                  Dense(128,activation="relu"),
                  Dropout(0.3),
                  Dense(10,activation="softmax")])
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])
model.fit(X_train, y_train, epochs=50)
loss,accuracy=model.evaluate(
    X_test,
    y_test
)
print("Accuracy:",accuracy)
prediction=model.predict(
    X_test[0:1]
)
predict_digit=np.argmax(prediction)
print(predict_digit)
print("predicted:",predict_digit)
print("actual:",y_test[0])
model.save("digit_model.h5")


