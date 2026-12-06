from modules.load_dataframe import load_data

from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, f1_score

def logistic_regression_classification():
    new_df = load_data()

    # Imputation for missing values
    imputer = SimpleImputer(strategy='mean')  # Change strategy if needed
    X = new_df.drop('target', axis=1)
    y = new_df['target']

    X_imputed = imputer.fit_transform(X)  # Apply imputation

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X_imputed, y, test_size=0.3, random_state=42)

    # Logistic Regression Model
    log_reg = LogisticRegression(random_state=42,max_iter=1000)
    log_reg.fit(X_train, y_train)

    # Predictions
    y_pred = log_reg.predict(X_test)
    y_prob = log_reg.predict_proba(X_test)[:, 0]  # Probability of 'hypothyroid'

    # Encode categorical labels
    label_encoder = LabelEncoder()
    y_test_numeric = label_encoder.fit_transform(y_test)
    y_test_inverted = 1 - y_test_numeric  # Make 'hypothyroid' = 1 and 'negative' = 0

    # Accuracy
    accuracy = accuracy_score(y_test, y_pred)

    # Save results
    with open("Scores.txt", "a") as file:
        file.write(f"Logistic Regression Classification Report:\n{classification_report(y_test, y_pred)}\n")
    
    y_pred_encoded = label_encoder.transform(y_pred)
    y_pred_inverted = 1 - y_pred_encoded

    f1 = f1_score(y_test_inverted, y_pred_inverted, average="weighted")  # or pos_label=1 if using encoded labels

    return y_test_inverted, y_prob, y_test, y_pred, accuracy,f1
