
# Task 03 - Cat vs Dog Classification using SVM + HOG
# Works with folder:
# cats_dogs_small/
#   ├── cat/
#   └── dog/

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

from skimage.feature import hog
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay

IMG_SIZE = 64
DATASET = "cats_dogs_small"

images = []
features = []
labels = []

def hog_features(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return hog(
        gray,
        orientations=9,
        pixels_per_cell=(8,8),
        cells_per_block=(2,2),
        block_norm="L2-Hys"
    )

for cls,label in [("cat",0),("dog",1)]:
    folder=os.path.join(DATASET,cls)
    for f in os.listdir(folder):
        path=os.path.join(folder,f)
        img=cv2.imread(path)
        if img is None:
            continue
        img=cv2.resize(img,(IMG_SIZE,IMG_SIZE))
        images.append(img)
        features.append(hog_features(img))
        labels.append(label)

X=np.array(features)
y=np.array(labels)
images=np.array(images)

print("="*60)
print("Dataset Loaded Successfully!")
print("Total Images :",len(X))

X_train,X_test,y_train,y_test,img_train,img_test=train_test_split(
    X,y,images,test_size=0.2,random_state=42,stratify=y)

model=SVC(kernel="rbf",C=10,gamma="scale")
print("\nTraining...")
model.fit(X_train,y_train)

pred=model.predict(X_test)
acc=accuracy_score(y_test,pred)

print("\nAccuracy : {:.2f}%".format(acc*100))
print("\nClassification Report\n")
print(classification_report(y_test,pred,target_names=["Cat","Dog"]))

cm=confusion_matrix(y_test,pred)
disp=ConfusionMatrixDisplay(cm,display_labels=["Cat","Dog"])
disp.plot(cmap="Blues",values_format="d")
plt.title("Confusion Matrix")
plt.savefig("confusion_matrix.png",dpi=300)
plt.show()

plt.figure(figsize=(10,8))
plt.suptitle("Cat vs Dog Sample Images",fontsize=18)

for i in range(min(9,len(img_test))):
    plt.subplot(3,3,i+1)
    plt.imshow(cv2.cvtColor(img_test[i],cv2.COLOR_BGR2RGB))
    title="Cat" if y_test[i]==0 else "Dog"
    plt.title(title,fontsize=13)
    plt.axis("off")

plt.tight_layout()
plt.savefig("prediction_results.png",dpi=300)
plt.show()

print("\nTask 3 Completed Successfully!")
