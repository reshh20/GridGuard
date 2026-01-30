import pandas as pd
import numpy as np
import xgboost as xgb
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from imblearn.over_sampling import SMOTE

# ---------- Load Dataset ----------
df = pd.read_excel(r"C:\Users\resh1\OneDrive\Reshma2\LnT\Weather_Grid_Data.xlsx")

# ---------- Feature Engineering ----------
df['Load_per_Voltage'] = df['Load_MW'] / df['Voltage_V']
df['Pressure_Deviation'] = df['Pressure_hPa'] - df['Pressure_hPa'].mean()

# ---------- Define Features & Target ----------
feature_cols = ['Wind_Speed_kmph', 'Rainfall_mm', 'Pressure_hPa',
                'Voltage_V', 'Load_MW', 'Past_Outages_Count',
                'Load_per_Voltage', 'Pressure_Deviation']

X = df[feature_cols]
y = df['Blackout_Risk']

# ---------- Balance Classes with SMOTE ----------
smote = SMOTE(random_state=42)
X_balanced, y_balanced = smote.fit_resample(X, y)

# ---------- Train-Test Split ----------
X_train, X_test, y_train, y_test = train_test_split(
    X_balanced, y_balanced, test_size=0.2, random_state=42, stratify=y_balanced)

# ---------- XGBoost Classifier with Best Params ----------
best_params = {
    'colsample_bytree': 0.8,
    'learning_rate': 0.05,
    'max_depth': 5,
    'n_estimators': 200,
    'subsample': 1.0
}

model = xgb.XGBClassifier(**best_params, use_label_encoder=False, eval_metric='logloss')
model.fit(X_train, y_train)

# ---------- Evaluation ----------
y_pred = model.predict(X_test)

print("\n✅ Accuracy:", accuracy_score(y_test, y_pred))
print("\n✅ Classification Report:\n", classification_report(y_test, y_pred))
print("\n✅ Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# ---------- Plot Feature Importance ----------
xgb.plot_importance(model, importance_type='gain')
plt.title("Feature Importance")
plt.tight_layout()
plt.show()

# ---------- Export Predictions ----------
results = X_test.copy()
results['Actual'] = y_test.values
results['Predicted'] = y_pred
results.to_excel("Improved_Predictions.xlsx", index=False)
print("\n✅ Predictions saved to 'Improved_Predictions.xlsx'")
