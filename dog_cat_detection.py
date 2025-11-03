import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib


dataset_path = "dataset" 

X = []
y = []

img_size = 64

for label in os.listdir(dataset_path):
    class_path = os.path.join(dataset_path, label)
    if os.path.isdir(class_path):
        for file in os.listdir(class_path):
            file_path = os.path.join(class_path, file)
            img = cv2.imread(file_path, cv2.IMREAD_COLOR)
            if img is not None:
                img = cv2.resize(img, (img_size, img_size))
                X.append(img)
                y.append(label)


X=np.array(X)
y=np.array(y)

X = X.reshape(X.shape[0], -1)
X = X / 255.0
le=LabelEncoder()
y_encoded = le.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

model = LogisticRegression(max_iter=1000)
model.fit(X_train , y_train)

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
cm= confusion_matrix(y_test, y_pred)
report = classification_report(y_test, y_pred, target_names=le.classes_)

print(f"Accuracy: {accuracy:.2f}")
print("Confusion Matrix:")
print(cm)
print("Classification Report:")
print(report)



def predict_image(file_path):
    img = cv2.imread(file_path, cv2.IMREAD_COLOR)
    img = cv2.resize(img, (img_size, img_size))
    img = img.reshape(1, -1) / 255.0
    pred = model.predict(img)
    return le.inverse_transform(pred)[0]

new_image_path = "test_images/images.jpg"
print("Prediction:", predict_image(new_image_path))



joblib.dump(model, "model_dog_cat.pkl")
joblib.dump(le, "label_encoder.pkl")
