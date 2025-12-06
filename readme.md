❤️ Heart Disease Prediction Using Random Forest

A simple, interactive machine-learning project for predicting heart disease based on patient data.

📌 Overview

This project uses machine learning (Random Forest Classifier) to predict whether a person is likely to have heart disease based on medical attributes such as age, cholesterol, chest pain type, blood pressure, etc.

The script:

Loads and prepares a heart disease dataset

Scales the features for better model performance

Trains a Random Forest model

Evaluates accuracy

Allows users to input their own values and get a prediction in real-time

Perfect for beginners exploring ML and health-data classification.

📁 Dataset

The project expects a file named:

heart.csv


This dataset must contain a target column where:

1 → Heart disease present

0 → No heart disease

🧠 Model Details

Algorithm: Random Forest Classifier

Estimators: 200 trees

Scaling: StandardScaler

Train/Test Split: 80% training, 20% testing

After training, it prints:

✔ Model Trained Successfully
✔ Accuracy Score


4️⃣ Enter patient details when prompted

Example:
Age: 45
Sex: 1
Chest Pain Type: 2
Resting Blood Pressure: 130
Cholesterol: 250
...
❤️⚠ RESULT: Patient is likely to have HEART DISEASE
OR
✅ RESULT: Patient is NORMAL (No heart disease detected)

