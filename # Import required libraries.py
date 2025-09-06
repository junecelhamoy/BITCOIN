# Import required libraries
import matplotlib.pyplot as plt

# Example metrics data (replace these with your actual metrics)
models = ["Decision Tree", "Naïve Bayes", "Logistic Regression", "SVM", "Random Forest", "KNN"]
accuracy = [0.85, 0.78, 0.88, 0.87, 0.91, 0.80]
precision = [0.84, 0.76, 0.87, 0.85, 0.90, 0.78]
recall = [0.83, 0.75, 0.86, 0.84, 0.89, 0.77]
f1_score = [0.84, 0.75, 0.87, 0.85, 0.90, 0.78]

# Create the bar chart
plt.figure(figsize=(12, 8))
x = range(len(models))
plt.bar(x, accuracy, width=0.15, label='Accuracy', align='center')
plt.bar([p + 0.15 for p in x], precision, width=0.15, label='Precision', align='center')
plt.bar([p + 0.30 for p in x], recall, width=0.15, label='Recall', align='center')
plt.bar([p + 0.45 for p in x], f1_score, width=0.15, label='F1-Score', align='center')
plt.xticks([p + 0.22 for p in x], models, rotation=45)
plt.ylim(0, 1)
plt.title('Model Performance Metrics', fontsize=16)
plt.xlabel('Models', fontsize=12)
plt.ylabel('Score', fontsize=12)
plt.legend()
plt.tight_layout()
plt.show()
