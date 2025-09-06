import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import cross_validate, cross_val_predict
from sklearn.metrics import make_scorer, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

# Load dataset
file_path = 'BITCOIN.csv'
data = pd.read_csv(file_path)

# Convert 'Date' to datetime format if not already done
if 'Date' in data.columns:
    data['Date'] = pd.to_datetime(data['Date'])

# Create a binary target variable: Price Change (1 = price increased, 0 = price decreased or remained same)
data['Price_Change'] = (data['Price ($)'].diff() > 0).astype(int)
data_cleaned = data.dropna()  # Remove NaN values caused by the diff() operation

# Extract features (Open, High, Low, Volume) and target variable (Price_Change)
features = ['Open', 'High', 'Low', 'Vol']
X = data_cleaned[features]
y = data_cleaned['Price_Change']

# Define classification models
models = {
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Naïve Bayes": GaussianNB(),
    "Logistic Regression": LogisticRegression(random_state=42, max_iter=1000),
    "Support Vector Machine": SVC(probability=True, random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5)
}

# Define scoring metrics with zero_division handling
scoring = {
    "accuracy": make_scorer(accuracy_score),
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0)
}

# Function to calculate performance metrics from cross-validation results
def calculate_metrics(cv_results, X, y, model):
    # Calculate the average of each metric across all folds
    metrics = {
        "Accuracy": cv_results['test_accuracy'].mean(),
        "Precision": cv_results['test_precision'].mean(),
        "Recall (Sensitivity)": cv_results['test_recall'].mean(),
        "F1-Score": cv_results['test_f1'].mean(),
    }

    # Calculate Specificity (TN / (TN + FP)) using the confusion matrix
    y_pred = cross_val_predict(model, X, y, cv=10)
    tn, fp, fn, tp = confusion_matrix(y, y_pred).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    metrics["Specificity"] = specificity

    return metrics

# Train and evaluate each model with 10-fold cross-validation
results = {}

for model_name, model in models.items():
    # Perform 10-fold cross-validation and calculate the performance metrics
    cv_results = cross_validate(model, X, y, cv=10, scoring=scoring, n_jobs=-1)
    # Calculate metrics for each model
    results[model_name] = calculate_metrics(cv_results, X, y, model)

# Convert results to a DataFrame for better readability
metrics_df = pd.DataFrame(results).T

# Print the DataFrame with slanted column names
print(metrics_df.to_string(header=True, index=True))

# Plotting the results using bar charts for each metric
ax = metrics_df.plot(kind='bar', figsize=(12, 8), colormap='viridis', ylim=(0, 1))
plt.title('Model Performance Metrics', fontsize=16)
plt.xlabel('Models', fontsize=12)
plt.ylabel('Score', fontsize=12)
plt.xticks(rotation=45)
plt.tight_layout()

# Annotate each bar with the corresponding value
for p in ax.patches:
    height = p.get_height()
    ax.annotate(f'{height:.2f}', 
                (p.get_x() + p.get_width() / 2., height), 
                ha='center', va='bottom', 
                fontsize=6, color='black', 
                xytext=(0, 8), textcoords='offset points')

# Show the bar chart
plt.show()

# Plot the historical Bitcoin price (Price ($)) over time
plt.figure(figsize=(14, 6))
plt.plot(data_cleaned['Date'], data_cleaned['Price ($)'], label='Bitcoin Price', color='blue', linewidth=2)
plt.title('Historical Bitcoin Price', fontsize=16)
plt.xlabel('Date', fontsize=12)
plt.ylabel('Price ($)', fontsize=12)
plt.xticks(rotation=45)
plt.tight_layout()
plt.legend()
plt.grid()
plt.show()
