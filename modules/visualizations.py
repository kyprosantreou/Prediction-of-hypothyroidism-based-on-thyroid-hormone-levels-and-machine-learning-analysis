import math
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from sklearn.metrics import confusion_matrix, roc_curve,roc_auc_score

from modules.load_dataframe import load_data

def roc_visualization(best_algorithm_results, best_algorithm):
    y_test_inverted, y_prob, _, _, _, _ = best_algorithm_results
    fpr, tpr, _ = roc_curve(y_test_inverted, y_prob)
    auc = roc_auc_score(y_test_inverted, y_prob)

    plt.figure(figsize=(6, 6))
    plt.plot(fpr, tpr, color='blue', lw=2, label=f"ROC Curve (AUC = {auc:.2f})")
    plt.plot([0, 1], [0, 1], color='gray', linestyle='--')

    plt.xlabel("False Positive Rate (FPR)")
    plt.ylabel("True Positive Rate (TPR)")
    plt.title(f"ROC Curve for {best_algorithm}")
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.show() 


def confusion_matrix_visualization(best_algorithm_results,best_algorithm):
    _,_,y_test,y_pred,_,_ = best_algorithm_results
    
    cm = confusion_matrix(y_test, y_pred)
    labels = ['Hypothyroid', 'Negative']

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, cmap='Blues', fmt='g', cbar=False, xticklabels=labels, yticklabels=labels)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title(f'Confusion Matrix for {best_algorithm}')

    plt.show() 

def plot_multiple_roc_curves(models_results, models_names):
    plt.figure(figsize=(12, 8))
    
    for model_results, model_name in zip(models_results, models_names):
        y_test_inverted, y_prob, _, _, _, _ = model_results
        fpr, tpr, _ = roc_curve(y_test_inverted, y_prob)
        auc = roc_auc_score(y_test_inverted, y_prob)

        plt.plot(fpr, tpr, lw=2, label=f"{model_name} (AUC = {auc:.2f})")

    
    plt.plot([0, 1], [0, 1], color='gray', linestyle='--')

    plt.xlabel("False Positive Rate (FPR)")
    plt.ylabel("True Positive Rate (TPR)")
    plt.title("Comparison of ROC Curves")
    plt.legend(loc="lower right")
    plt.grid(True)

    plt.show()

def plot_model_accuracies(models_results, models_names):
    # Extract accuracies from the model results
    accuracies = np.array([result[4] for result in models_results])  # Accuracy stored at index 4

    # Define a color gradient
    colors = sns.color_palette("viridis", len(models_names))

    # Set Seaborn style
    sns.set_style("whitegrid")

    # Create figure
    plt.figure(figsize=(12, 9))
    bars = plt.bar(models_names, accuracies, color=colors, edgecolor='black', linewidth=1.2, alpha=0.9)

    # Add labels and title
    plt.xlabel("Machine Learning Models", fontsize=14, fontweight='bold', color="#333")
    plt.ylabel("Accuracy Score", fontsize=14, fontweight='bold', color="#333")
    plt.title("Model Accuracy Comparison", fontsize=16, fontweight='bold', color="#222")
    
    plt.ylim(0, 1.1)  # Extend limit slightly for better readability
    plt.xticks(rotation=30, fontsize=12, ha="right")  # Rotate labels slightly

    # Add accuracy values on top of bars
    for bar, acc in zip(bars, accuracies):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, 
                 f"{acc*100:.2f}%", ha='center', va='bottom', fontsize=12, 
                 fontweight='bold', color='white', bbox=dict(facecolor='black', edgecolor='none', boxstyle='round,pad=0.3'))

    # Add a light grid
    plt.grid(axis='y', linestyle='--', alpha=0.6)

    # Show the plot
    plt.show()

def plot_model_f1_scores(models_results, models_names):
    # Extract F1 scores from the model results
    f1_scores = np.array([result[5] for result in models_results])  # F1 score stored at index 5

    # Define a color gradient
    colors = sns.color_palette("rocket", len(models_names))

    # Set Seaborn style
    sns.set_style("whitegrid")

    # Create figure
    plt.figure(figsize=(12, 9))
    bars = plt.bar(models_names, f1_scores, color=colors, edgecolor='black', linewidth=1.2, alpha=0.9)

    # Add labels and title
    plt.xlabel("Machine Learning Models", fontsize=14, fontweight='bold', color="#333")
    plt.ylabel("F1 Score", fontsize=14, fontweight='bold', color="#333")
    plt.title("Model F1 Score Comparison", fontsize=16, fontweight='bold', color="#222")

    plt.ylim(0, 1.1)
    plt.xticks(rotation=30, fontsize=12, ha="right")

    # Add F1 score values on top of bars
    for bar, f1 in zip(bars, f1_scores):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, 
                 f"{f1:.2f}", ha='center', va='bottom', fontsize=12, 
                 fontweight='bold', color='white', bbox=dict(facecolor='black', edgecolor='none', boxstyle='round,pad=0.3'))

    plt.grid(axis='y', linestyle='--', alpha=0.6)
    plt.show()

def plot_all_confusion_matrices(models_results, models_names):    
    num_models = len(models_results)
    cols = 4  # Number of columns in the grid
    rows = math.ceil(num_models / cols)  # Number of rows needed

    plt.figure(figsize=(cols * 4, rows * 4))  # Adjust size based on number of models

    for i, (model_results, model_name) in enumerate(zip(models_results, models_names), 1):
        _, _, y_test, y_pred, _, _ = model_results
        cm = confusion_matrix(y_test, y_pred)

        labels = ['Hypothyroid', 'Negative']

        plt.subplot(rows, cols, i)
        sns.heatmap(cm, annot=True, cmap="GnBu", fmt='g', cbar=False, xticklabels=labels, yticklabels=labels)
        plt.title(f'Confusion Matrix\n{model_name}', fontsize=14)
        plt.xlabel('Predicted', fontsize=12)
        plt.ylabel('Actual', fontsize=12)

    plt.tight_layout()
    plt.show()

def coreletion_heatmap(new_df):

    numeric_df = new_df.select_dtypes(include=['number'])

    # Compute the correlation matrix
    correlation_matrix = numeric_df.corr()

    # Plot the heatmap
    plt.figure(figsize=(12, 8))
    sns.heatmap(correlation_matrix, annot=True, fmt=".2f", cmap="coolwarm", cbar=True)

    # Customize the plot
    plt.title("Correlation Heatmap", fontsize=16, fontweight='bold')
    plt.show()

def tsh_boxplot():
    new_df = load_data()

    # Filter hypothyroid males and females
    women_df = new_df[(new_df['sex_F'] == True) & (new_df['target'] == "hypothyroid")].copy()
    women_df['Sex'] = 'Female'

    men_df = new_df[(new_df['sex_M'] == True) & (new_df['target'] == "hypothyroid")].copy()
    men_df['Sex'] = 'Male'

    # Combine data
    combined_df = pd.concat([women_df, men_df])

    # Plot
    plt.figure(figsize=(10, 6))
    sns.boxplot(x='Sex', y='TSH', data=combined_df, hue='Sex', palette={'Female': 'purple', 'Male': 'darkblue'}, legend=False)

    plt.xlabel('Sex')
    plt.ylabel('TSH (Thyroid Stimulating Hormone)')
    plt.title('TSH Distribution in Hypothyroid Women vs Men')
    plt.grid(True, axis='y', linestyle='--', alpha=0.6)
    plt.show()

def ft4_boxplot():
    new_df = load_data()

    # Filter hypothyroid males and females
    women_df = new_df[(new_df['sex_F'] == True) & (new_df['target'] == "hypothyroid")].copy()
    women_df['Sex'] = 'Female'

    men_df = new_df[(new_df['sex_M'] == True) & (new_df['target'] == "hypothyroid")].copy()
    men_df['Sex'] = 'Male'

    # Combine data
    combined_df = pd.concat([women_df, men_df])

    # Plot
    plt.figure(figsize=(10, 6))
    sns.boxplot(x='Sex', y='TT4', data=combined_df, hue='Sex', palette={'Female': 'purple', 'Male': 'darkblue'}, legend=False)

    plt.xlabel('Sex')
    plt.ylabel('TT4 (Free thyroxine index)')
    plt.title('TT4 Distribution in Hypothyroid Women vs Men')
    plt.grid(True, axis='y', linestyle='--', alpha=0.6)
    plt.show()
