from matplotlib import pyplot as plt
from modules.load_dataframe import load_data

from sklearn.tree import plot_tree
from sklearn.calibration import LabelEncoder
from sklearn.ensemble import RandomForestClassifier  
from sklearn.model_selection import train_test_split
from sklearn.discriminant_analysis import StandardScaler
from sklearn.metrics import classification_report, accuracy_score, f1_score

def random_forest_classification():
    new_df = load_data()
   
    scaler = StandardScaler()

    X = new_df.drop('target', axis=1)
    y = new_df['target']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)


    rf = RandomForestClassifier(n_estimators=100, random_state=42) 

    rf.fit(X_train, y_train)

    # Prediction
    y_pred = rf.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    # Encode categorical labels (convert 'hypothyroid' and 'negative' to 0 and 1)
    label_encoder = LabelEncoder()
    y_test_numeric = label_encoder.fit_transform(y_test)
    y_test_inverted = 1 - y_test_numeric  # Make 'hypothyroid' = 1 and 'negative' = 0

    y_prob = rf.predict_proba(X_test)[:, 0]  # Now selecting 'hypothyroid'

    accuracy = accuracy_score(y_test, y_pred)

    with open("Scores.txt", "a") as file:
        file.write(f"Random Forest Classifier Classification Report:\n{classification_report(y_test, y_pred)}\n")
    
    y_pred_encoded = label_encoder.transform(y_pred)
    y_pred_inverted = 1 - y_pred_encoded

    f1 = f1_score(y_test_inverted, y_pred_inverted, average="weighted")  # or pos_label=1 if using encoded labels

    return y_test_inverted, y_prob, y_test, y_pred, accuracy,f1