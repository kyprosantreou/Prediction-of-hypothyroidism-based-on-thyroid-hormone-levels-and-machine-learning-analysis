from modules.load_dataframe import load_data

import shap
import matplotlib.pyplot as plt

from xgboost import XGBClassifier
from sklearn.calibration import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.discriminant_analysis import StandardScaler
from sklearn.metrics import classification_report, accuracy_score, f1_score

def xgboost_classification():
    new_df = load_data()

    label_encoder = LabelEncoder()
    new_df["target"] = label_encoder.fit_transform(new_df["target"])

   
    X = new_df.drop('target', axis=1)
    y = new_df['target']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    xgbc = XGBClassifier(
            n_estimators=120,
            learning_rate=0.01,
            max_depth=5,
            subsample=0.7
        )

    xgbc.fit(X_train, y_train)

    # SHAP values for interpretability
    explainer = shap.Explainer(xgbc)
    shap_values = explainer(X_test)
    shap.summary_plot(shap_values, X_test, show=False)

    plt.title("XGBoost SHAP Summary Plot for Feature Importance for Hypothyroidism", fontsize=14)
    plt.tight_layout()
    plt.show()

    # Prediction
    y_pred = xgbc.predict(X_test)

    label_encoder = LabelEncoder()
    y_test_numeric = label_encoder.fit_transform(y_test)
    y_test_inverted = 1 - y_test_numeric  # Make 'hypothyroid' = 1 and 'negative' = 0

    y_prob = xgbc.predict_proba(X_test)[:, 0]  # Now selecting 'hypothyroid'

    accuracy = accuracy_score(y_test, y_pred)

    with open("Scores.txt", "a") as file:
        file.write(f"XGBoost Classifier Classification Report:\n{classification_report(y_test, y_pred)}\n")

    y_pred_encoded = label_encoder.transform(y_pred)
    y_pred_inverted = 1 - y_pred_encoded

    f1 = f1_score(y_test_inverted, y_pred_inverted, average="weighted")  # or pos_label=1 if using encoded labels

    
    return y_test_inverted, y_prob, y_test, y_pred, accuracy,f1