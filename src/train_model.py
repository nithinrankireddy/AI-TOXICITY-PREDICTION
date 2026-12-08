
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    average_precision_score,
    precision_recall_curve
)

# Load generated features
df = pd.read_csv("data/features.csv")

# Remove molecules with unknown target
df = df.dropna(subset=["Target"])

# Select molecular descriptors
feature_names = [
    "MolWt",
    "LogP",
    "TPSA",
    "HBD",
    "HBA",
    "RotBonds",
    "RingCount"
]

X = df[feature_names]
y = df["Target"].astype(int)

print("Target distribution:")
print(y.value_counts())

# Split: 60% training, 20% validation, 20% testing
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.40,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("\nDataset sizes:")
print("Training:", len(X_train))
print("Validation:", len(X_val))
print("Testing:", len(X_test))

# Train model
model = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# Select threshold using validation data
val_probabilities = model.predict_proba(X_val)[:, 1]

precision, recall, thresholds = precision_recall_curve(
    y_val,
    val_probabilities
)

f1_scores = (
    2 * precision[:-1] * recall[:-1]
    / (precision[:-1] + recall[:-1] + 1e-10)
)

best_index = f1_scores.argmax()
best_threshold = float(thresholds[best_index])

print("\nSelected threshold:", round(best_threshold, 4))
print("Validation F1:", round(f1_scores[best_index], 4))

# Evaluate on untouched test data
test_probabilities = model.predict_proba(X_test)[:, 1]

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

print("\nTest Average Precision:")
print(average_precision_score(y_test, test_probabilities))

print("\nTest Classification Report:")
print(
    classification_report(
        y_test,
        test_predictions,
        labels=[0, 1],
        target_names=["Non-Toxic", "Toxic"],
        zero_division=0
    )
)

print("\nTest Confusion Matrix:")
print(confusion_matrix(y_test, test_predictions, labels=[0, 1]))

# Save model, threshold and feature names
joblib.dump(
    {
        "model": model,
        "threshold": best_threshold,
        "features": feature_names
    },
    "model/toxicity_model.pkl"
)

print("\nModel and threshold saved successfully!")
