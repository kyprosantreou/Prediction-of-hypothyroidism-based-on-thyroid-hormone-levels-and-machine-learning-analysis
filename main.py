import os
from modules import *

def main():
    
    if os.path.exists("Scores.txt"):
        os.remove("Scores.txt")
    
    # Load Data
    new_df = load_data()
    print(f"Dataframe head:\n {new_df.head()}\n")

    # Print the counts of each class in the target column
    class_counts = new_df['target'].value_counts()
    print(f"Class counts:\n{class_counts}\n")

    results = {}
    models_results = []  # To store all models' results
    models_names = []  # To store model names

    # Run classifiers and store their scores (assuming they return accuracy)
    xgboost_results = xgboost_classification()
    results['XGBOOST'] = xgboost_results
    models_results.append(xgboost_results)
    models_names.append("XGBoost")

    decision_tree_results = decision_tree_classification()
    results['Decision Tree'] = decision_tree_results
    models_results.append(decision_tree_results)
    models_names.append("Decision Tree")

    random_forest_results = random_forest_classification()
    results['Random Forest'] = random_forest_results
    models_results.append(random_forest_results)
    models_names.append("Random Forest")

    knn_results = knn_classification()
    results['KNN'] = knn_results
    models_results.append(knn_results)
    models_names.append("KNN")

    logistic_regression_results = logistic_regression_classification()
    results['Logistic Regression'] = logistic_regression_results
    models_results.append(logistic_regression_results)
    models_names.append("Logistic Regression")

    svm_results = svm_classification()
    results['SVM'] = svm_results
    models_results.append(svm_results)
    models_names.append("SVM")

    gradient_boosting_results = gradient_boosting_classification()
    results['Gradient Boosting'] = gradient_boosting_results
    models_results.append(gradient_boosting_results)
    models_names.append("Gradient Boosting")

    # Find the best classifier based on accuracy
    best_algorithm = max(results, key=lambda x: results[x][4])
    best_algorithm_results = results[best_algorithm]

    result = f"Best Algorithm: {best_algorithm} with Score: {(best_algorithm_results[4]*100):.2f}%"

    line_length = len(result)

    # Print the dynamically sized border and the message
    print("\n" + "=" * line_length)
    print(result)
    print("=" * line_length)

    # Visualizations
    coreletion_heatmap(new_df)
    roc_visualization(best_algorithm_results, best_algorithm)
    confusion_matrix_visualization(best_algorithm_results, best_algorithm)
    plot_all_confusion_matrices(models_results, models_names)

    # Plot all ROC and accuracies curves for the models
    plot_multiple_roc_curves(models_results, models_names)
    plot_model_accuracies(models_results, models_names)
    plot_model_f1_scores(models_results, models_names)
    
    tsh_boxplot()
    ft4_boxplot()
    
if __name__ == "__main__":
    main()
