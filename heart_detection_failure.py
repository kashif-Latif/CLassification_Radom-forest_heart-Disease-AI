import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

df = pd.read_csv("heart.csv")
print("Dataset loaded successfully!")
print(df.head())

X = df.drop("target", axis=1)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)
acc = accuracy_score(y_test, y_pred)

print(f"\n✅ Model Trained Successfully!")
print(f"✅ Accuracy: {acc * 100:.2f}%")

def predict_heart_disease():
    print("\n============================")
    print(" ENTER SYMPTOMS (NUMERIC) ")
    print("============================")

    age = int(input("Age: "))
    sex = int(input("Sex (1=Male, 0=Female): "))
    cp = int(input("Chest Pain Type (0–3): "))
    trestbps = int(input("Resting Blood Pressure: "))
    chol = int(input("Cholesterol: "))
    fbs = int(input("Fasting Blood Sugar (1=True,0=False): "))
    restecg = int(input("Rest ECG (0–2): "))
    thalach = int(input("Max Heart Rate: "))
    exang = int(input("Exercise Induced Angina (1/0): "))
    oldpeak = float(input("Oldpeak: "))
    slope = int(input("Slope (0–2): "))
    ca = int(input("Number of Major Vessels (0–3): "))
    thal = int(input("Thal (1–3): "))

    user_data = [[age, sex, cp, trestbps, chol, fbs, restecg,
                  thalach, exang, oldpeak, slope, ca, thal]]

    user_df = pd.DataFrame(user_data, columns=[
        "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
        "thalach", "exang", "oldpeak", "slope", "ca", "thal"
    ])

    user_scaled = scaler.transform(user_data)
    result = model.predict(user_scaled)[0]

    print(user_df.to_string(index=False))

    if result == 1:
        print("❤️⚠ RESULT: Patient is likely to have HEART DISEASE")
    else:
        print("✅ RESULT: Patient is NORMAL (No heart disease detected)")

predict_heart_disease()
