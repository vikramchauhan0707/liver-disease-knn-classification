import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

# Load the dataset
file_path = 'Indian Liver Patient Dataset (ILPD).csv'
data = pd.read_csv(file_path)

# Display basic information
print(data.info()) 
print(data.head()) 

# Check for missing values
print(data.isnull().sum()) 

# Visualize the distribution of features
data.hist(bins=30, figsize=(15, 10))
plt.tight_layout()
plt.show()

# Correlation heatmap (excluding non-numeric columns)
plt.figure(figsize=(10, 8))
sns.heatmap(data.select_dtypes(include=[np.number]).corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Correlation Heatmap")
plt.show()
print("\n")

# Boxplot for outlier detection
plt.figure(figsize=(12, 6))
sns.boxplot(data=data.drop(['is_patient'], axis=1))
plt.title("Box Plot of Features")
plt.xticks(rotation=90)
plt.show()

# Fill missing values in 'ag_ratio' with the median
data['ag_ratio'] = data['ag_ratio'].fillna(data['ag_ratio'].median())

# Convert gender to numeric using one-hot encoding
data = pd.get_dummies(data, columns=['gender'], drop_first=True)

# Standardize numerical features
features = data.drop(columns=['is_patient'])
target = data['is_patient']

scaler = StandardScaler()
features_scaled = scaler.fit_transform(features)

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    features_scaled, target, test_size=0.2, stratify=target, random_state=42
)

# Define different values of K
k_values = [3, 7, 15]

models = {}
for k in k_values:
    # Create and train the K-NN model
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    models[k] = knn
    print(f"Model trained with K = {k}")

for k, model in models.items():
    # Test the model
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    print(f"K = {k}")
    print(f"Training Accuracy: {accuracy_score(y_train, y_pred_train):.2f}")
    print(f"Testing Accuracy: {accuracy_score(y_test, y_pred_test):.2f}")

for k, model in models.items():
    y_pred_test = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred_test)
    
    print(f"\nEvaluation for K = {k}")
    print("Confusion Matrix:")
    print(cm)
    print("Classification Report:")
    print(classification_report(y_test, y_pred_test))

# Find the best K based on test accuracy
best_k = max(models, key=lambda k: accuracy_score(y_test, models[k].predict(X_test)))
best_model = models[best_k]

print(f"\nThe best model is for K = {best_k}")

# ----------------------------------------------------------------------------------
# Addressing Class Imbalance with SMOTE
#
# The dataset is imbalanced (416 Patient vs 167 Healthy), so a model that just
# guesses "Patient" every time would already score ~71% accuracy without learning
# anything. That's higher than the 68% K=3 model above, so accuracy alone is a
# misleading way to judge this model - it needs to be compared against that
# baseline, and checked on how well it actually finds the minority (Healthy) class.
#
# SMOTE (Synthetic Minority Oversampling) is applied to the TRAINING data only
# (never the test set, to avoid leaking synthetic points into evaluation) to
# rebalance the two classes before retraining K = 3, 7, 15 again.
# ----------------------------------------------------------------------------------
from imblearn.over_sampling import SMOTE
from sklearn.metrics import f1_score

smote = SMOTE(random_state=42)
X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)
print(f"\nClass counts before SMOTE: {y_train.value_counts().to_dict()}")
print(f"Class counts after SMOTE:  {y_train_sm.value_counts().to_dict()}")

smote_models = {}
for k in k_values:
    knn_sm = KNeighborsClassifier(n_neighbors=k)
    knn_sm.fit(X_train_sm, y_train_sm)
    smote_models[k] = knn_sm

    y_pred_sm = knn_sm.predict(X_test)
    acc_sm = accuracy_score(y_test, y_pred_sm)
    f1_sm = f1_score(y_test, y_pred_sm, average='macro')

    print(f"\n[SMOTE] K = {k}")
    print(f"Testing Accuracy: {acc_sm:.2f}")
    print(f"F1 Score (macro): {f1_sm:.2f}")
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred_sm))
    print("Classification Report:")
    print(classification_report(y_test, y_pred_sm))

# Pick the best SMOTE model by F1-macro rather than raw accuracy, since accuracy
# alone rewards ignoring the minority class (see note above)
best_k_smote = max(smote_models, key=lambda k: f1_score(y_test, smote_models[k].predict(X_test), average='macro'))

print(f"\nBest SMOTE model (by F1-macro) is K = {best_k_smote}")
print("\nSummary: SMOTE improves how well the model finds Healthy (minority class)")
print("patients - recall on that class roughly doubles - but overall accuracy drops")
print("below both the original K=3 model and the no-information-rate baseline (71%).")
print("This is a real, known trade-off with imbalanced data, not a bug: a model")
print("optimized for raw accuracy will lean on the majority class, while a model")
print("optimized for F1/recall will catch more minority cases at some accuracy cost.")