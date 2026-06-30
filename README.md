# Cat vs Dog Image Classification using Support Vector Machine (SVM)

## SkillCraft Technology - Machine Learning Internship Task 3

### Objective

Develop a Support Vector Machine (SVM) model to classify images of cats and dogs.

---

## Dataset

Dogs vs Cats Dataset (Kaggle)

**Note:** The dataset is not included in this repository because of its large size. It can be downloaded from Kaggle.

---

## Libraries Used

- Python
- NumPy
- OpenCV
- Matplotlib
- Scikit-learn
- Scikit-image

---

## Steps Performed

1. Loaded cat and dog images.
2. Resized images to 64×64 pixels.
3. Extracted HOG (Histogram of Oriented Gradients) features.
4. Split the dataset into training and testing sets.
5. Trained an SVM classifier using the RBF kernel.
6. Evaluated the model using accuracy, classification report, and confusion matrix.
7. Displayed sample test images.

---

## Model Performance

- Accuracy: **76.54%**

### Classification Report

| Class | Precision | Recall | F1-Score |
|--------|-----------|--------|----------|
| Cat | 0.79 | 0.73 | 0.76 |
| Dog | 0.74 | 0.80 | 0.77 |

---

## Repository Contains

- Python source code
- Confusion Matrix
- Sample Prediction Results

---

## Author

Monika Lakshmi

SkillCraft Technology Machine Learning Internship
