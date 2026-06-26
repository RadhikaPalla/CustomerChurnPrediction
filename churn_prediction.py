# ==========================================================
# CUSTOMER CHURN PREDICTION USING MACHINE LEARNING
# ==========================================================

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

print("=" * 60)
print("CUSTOMER CHURN PREDICTION PROJECT")
print("=" * 60)

# ==========================================================
# STEP 6 : LOAD DATASET
# ==========================================================

df = pd.read_csv("customer_churn.csv")

print("\nDataset Loaded Successfully!")

# ==========================================================
# STEP 7 : UNDERSTAND DATASET
# ==========================================================

print("\nFirst 5 Rows of Dataset")
print(df.head())

print("\nDataset Shape")
print(df.shape)

print("\nDataset Information")
df.info()

print("\nMissing Values")
print(df.isnull().sum())

# ==========================================================
# STEP 8 : DATA CLEANING
# ==========================================================

# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

# Fill missing values using median
df["TotalCharges"] = df["TotalCharges"].fillna(
    df["TotalCharges"].median()
)

# Remove customerID column
df.drop("customerID", axis=1, inplace=True)

print("\nData Cleaning Completed.")

# ==========================================================
# STEP 9 : EXPLORATORY DATA ANALYSIS (EDA)
# ==========================================================

# Graph 1 : Churn Distribution

plt.figure(figsize=(6,4))
sns.countplot(x="Churn", data=df)
plt.title("Customer Churn Distribution")
plt.tight_layout()
plt.show()

# Graph 2 : Contract Type vs Churn

plt.figure(figsize=(8,5))
sns.countplot(
    x="Contract",
    hue="Churn",
    data=df
)
plt.title("Contract Type vs Churn")
plt.xticks(rotation=15)
plt.tight_layout()
plt.show()

# Graph 3 : Monthly Charges Distribution

plt.figure(figsize=(8,5))
sns.histplot(
    df["MonthlyCharges"],
    bins=30,
    kde=True
)
plt.title("Monthly Charges Distribution")
plt.tight_layout()
plt.show()

print("\nEDA Completed Successfully.")

# ==========================================================
# STEP 10 : DATA ENCODING
# ==========================================================

# Convert target column

df["Churn"] = df["Churn"].map({
    "Yes":1,
    "No":0
})

# Convert categorical columns

df = pd.get_dummies(
    df,
    drop_first=True
)

print("Encoding Completed.")

# ==========================================================
# STEP 11 : SELECT FEATURES AND TARGET
# ==========================================================

X = df.drop("Churn", axis=1)

y = df["Churn"]

# ==========================================================
# STEP 12 : TRAIN TEST SPLIT
# ==========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("Train-Test Split Completed.")

# ==========================================================
# STEP 13 : FEATURE SCALING
# ==========================================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("Feature Scaling Completed.")

# ==========================================================
# STEP 14 : MODEL TRAINING
# ==========================================================

print("\nModel Used : Logistic Regression")

model = LogisticRegression(
    max_iter=3000,
    random_state=42
)

model.fit(X_train, y_train)

print("Model Training Completed.")

# ==========================================================
# STEP 15 : PREDICTION
# ==========================================================

y_pred = model.predict(X_test)

print("Prediction Completed.")

# ==========================================================
# STEP 16 : ACCURACY
# ==========================================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

print("\nAccuracy : {:.2f}%".format(
    accuracy * 100
))

# ==========================================================
# STEP 17 : CLASSIFICATION REPORT
# ==========================================================

print("\nClassification Report\n")

print(classification_report(
    y_test,
    y_pred
))

# ==========================================================
# STEP 18 : CONFUSION MATRIX
# ==========================================================

cm = confusion_matrix(
    y_test,
    y_pred
)

plt.figure(figsize=(6,5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.tight_layout()
plt.show()

# ==========================================================
# FINAL PROJECT RESULTS
# ==========================================================

print("=" * 60)
print("PROJECT RESULTS")
print("=" * 60)

print("Dataset Size       :", len(df))
print("Training Records   :", len(X_train))
print("Testing Records    :", len(X_test))
print("Algorithm Used     : Logistic Regression")
print("Accuracy           : {:.2f}%".format(accuracy * 100))

print("\nOutcome : Successfully predicted customer churn.")

print("\nConclusion:")
print("The project successfully analyzed telecom customer data and predicted customer churn using machine learning. Logistic Regression achieved good accuracy and helped identify customers who are likely to leave the company.")

print("\nPROJECT COMPLETED SUCCESSFULLY")