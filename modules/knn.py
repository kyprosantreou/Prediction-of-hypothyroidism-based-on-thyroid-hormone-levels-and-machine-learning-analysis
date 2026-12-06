from modules.load_dataframe import load_data

from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, f1_score

def knn_classification():
    new_df = load_data()

    # Imputation for missing values
    imputer = SimpleImputer(strategy='mean')  # You can change this to 'median', 'most_frequent', or 'constant'
    X = new_df.drop('target', axis=1)
    y = new_df['target']

    X_imputed = imputer.fit_transform(X)  # Apply imputation

    X_train, X_test, y_train, y_test = train_test_split(X_imputed, y, test_size=0.3, random_state=42)

    # KNN Model
    knn = KNeighborsClassifier(
        n_neighbors=15,
        weights='distance', 
        algorithm='auto',
        metric='euclidean',
        n_jobs=-1
        ) 
    knn.fit(X_train, y_train)

    # Prediction
    y_pred = knn.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    # Encode categorical labels
    label_encoder = LabelEncoder()
    y_test_numeric = label_encoder.fit_transform(y_test)
    y_test_inverted = 1 - y_test_numeric  # Make 'hypothyroid' = 1 and 'negative' = 0

    y_prob = knn.predict_proba(X_test)[:, 0]  # Probability of 'hypothyroid'

    # Save results
    with open("Scores.txt", "a") as file:
        file.write(f"KNN Classification Report:\n{classification_report(y_test, y_pred)}\n")

    y_pred_encoded = label_encoder.transform(y_pred)
    y_pred_inverted = 1 - y_pred_encoded

    f1 = f1_score(y_test_inverted, y_pred_inverted, average="weighted")  # or pos_label=1 if using encoded labels

    
    return y_test_inverted, y_prob, y_test, y_pred, accuracy,f1