# Loan Prediction Model using Random Forest Classifier

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score, roc_curve
import warnings
warnings.filterwarnings('ignore')

# Step 1: Create/Load Dataset
def create_sample_data():
    """Create sample loan data for demonstration"""
    np.random.seed(42)
    n_samples = 1000
    
    data = {
        'Gender': np.random.choice(['Male', 'Female'], n_samples),
        'Married': np.random.choice(['Yes', 'No'], n_samples),
        'Dependents': np.random.choice(['0', '1', '2', '3+'], n_samples),
        'Education': np.random.choice(['Graduate', 'Not Graduate'], n_samples),
        'Self_Employed': np.random.choice(['Yes', 'No'], n_samples),
        'ApplicantIncome': np.random.randint(1000, 10000, n_samples),
        'CoapplicantIncome': np.random.randint(0, 5000, n_samples),
        'LoanAmount': np.random.randint(50, 500, n_samples),
        'Loan_Amount_Term': np.random.choice([360, 180, 120], n_samples),
        'Credit_History': np.random.choice([1.0, 0.0], n_samples, p=[0.8, 0.2]),
        'Property_Area': np.random.choice(['Urban', 'Semiurban', 'Rural'], n_samples),
    }
    
    df = pd.DataFrame(data)
    # Create target variable based on logic
    df['Loan_Status'] = ((df['Credit_History'] == 1.0) & 
                          (df['ApplicantIncome'] + df['CoapplicantIncome'] > 4000)).astype(int)
    df['Loan_Status'] = df['Loan_Status'].map({1: 'Y', 0: 'N'})
    
    return df

# Load data
# df = pd.read_csv('loan_data.csv')  # If you have actual dataset
df = create_sample_data()

print("="*60)
print("LOAN PREDICTION MODEL - RANDOM FOREST CLASSIFIER")
print("="*60)
print(f"\nDataset Shape: {df.shape}")
print("\nFirst few rows:")
print(df.head())
print("\nTarget Distribution:")
print(df['Loan_Status'].value_counts())

# Step 2: Data Preprocessing
print("\n" + "="*60)
print("DATA PREPROCESSING")
print("="*60)

# Handle missing values
for col in df.columns:
    if df[col].dtype == 'object':
        df[col].fillna(df[col].mode()[0], inplace=True)
    else:
        df[col].fillna(df[col].median(), inplace=True)

print("\nMissing values handled!")

# Step 3: Advanced Feature Engineering
print("\n" + "="*60)
print("FEATURE ENGINEERING")
print("="*60)

# Create new features
df['Total_Income'] = df['ApplicantIncome'] + df['CoapplicantIncome']
df['Income_to_Loan_Ratio'] = df['Total_Income'] / (df['LoanAmount'] + 1)
df['Loan_to_Income_Ratio'] = df['LoanAmount'] / (df['Total_Income'] + 1)
df['EMI'] = df['LoanAmount'] / df['Loan_Amount_Term']

# Log transformation for skewed features
df['Log_ApplicantIncome'] = np.log1p(df['ApplicantIncome'])
df['Log_LoanAmount'] = np.log1p(df['LoanAmount'])

print("New features created:")
print("- Total_Income")
print("- Income_to_Loan_Ratio")
print("- Loan_to_Income_Ratio")
print("- EMI (Estimated Monthly Installment)")
print("- Log_ApplicantIncome")
print("- Log_LoanAmount")

# Step 4: Encode Categorical Variables
print("\n" + "="*60)
print("ENCODING CATEGORICAL VARIABLES")
print("="*60)

le = LabelEncoder()
categorical_cols = ['Gender', 'Married', 'Dependents', 'Education', 
                   'Self_Employed', 'Property_Area', 'Loan_Status']

for col in categorical_cols:
    df[col] = le.fit_transform(df[col])

print("Encoding completed!")

# Step 5: Prepare Features and Target
X = df.drop('Loan_Status', axis=1)
y = df['Loan_Status']

print(f"\nFeatures: {X.shape[1]} columns")
print(f"Samples: {X.shape[0]} rows")

# Step 6: Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTraining samples: {X_train.shape[0]}")
print(f"Testing samples: {X_test.shape[0]}")

# Step 7: Feature Scaling (optional for Random Forest but included for consistency)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Step 8: Train Random Forest Model (Basic)
print("\n" + "="*60)
print("TRAINING RANDOM FOREST MODEL (BASIC)")
print("="*60)

rf_basic = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

rf_basic.fit(X_train, y_train)
print("Basic model training completed!")

# Predictions
y_pred_basic = rf_basic.predict(X_test)
y_pred_proba_basic = rf_basic.predict_proba(X_test)[:, 1]

# Evaluation
accuracy_basic = accuracy_score(y_test, y_pred_basic)
roc_auc_basic = roc_auc_score(y_test, y_pred_proba_basic)

print(f"\nBasic Model Accuracy: {accuracy_basic:.4f}")
print(f"Basic Model ROC-AUC: {roc_auc_basic:.4f}")

# Step 9: Hyperparameter Tuning with GridSearchCV
print("\n" + "="*60)
print("HYPERPARAMETER TUNING (This may take a few minutes...)")
print("="*60)

param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [10, 20, 30, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'max_features': ['sqrt', 'log2']
}

rf_grid = RandomForestClassifier(random_state=42, n_jobs=-1)

grid_search = GridSearchCV(
    estimator=rf_grid,
    param_grid=param_grid,
    cv=5,
    scoring='roc_auc',
    n_jobs=-1,
    verbose=1
)

grid_search.fit(X_train, y_train)

print("\nBest Parameters:")
print(grid_search.best_params_)
print(f"\nBest Cross-Validation Score: {grid_search.best_score_:.4f}")

# Step 10: Train Final Model with Best Parameters
print("\n" + "="*60)
print("TRAINING OPTIMIZED MODEL")
print("="*60)

rf_optimized = grid_search.best_estimator_

# Predictions with optimized model
y_pred_opt = rf_optimized.predict(X_test)
y_pred_proba_opt = rf_optimized.predict_proba(X_test)[:, 1]

# Step 11: Cross-Validation
cv_scores = cross_val_score(rf_optimized, X_train, y_train, cv=5, scoring='accuracy')
print(f"\nCross-Validation Scores: {cv_scores}")
print(f"Mean CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

# Step 12: Model Evaluation
print("\n" + "="*60)
print("MODEL EVALUATION - OPTIMIZED RANDOM FOREST")
print("="*60)

accuracy_opt = accuracy_score(y_test, y_pred_opt)
roc_auc_opt = roc_auc_score(y_test, y_pred_proba_opt)

print(f"\nOptimized Model Accuracy: {accuracy_opt:.4f}")
print(f"Optimized Model ROC-AUC: {roc_auc_opt:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred_opt))

cm = confusion_matrix(y_test, y_pred_opt)
print("\nConfusion Matrix:")
print(cm)

# Step 13: Feature Importance Analysis
print("\n" + "="*60)
print("FEATURE IMPORTANCE ANALYSIS")
print("="*60)

feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': rf_optimized.feature_importances_
}).sort_values('Importance', ascending=False)

print("\nTop 10 Most Important Features:")
print(feature_importance.head(10))

# Step 14: Visualizations
fig, axes = plt.subplots(2, 3, figsize=(18, 12))

# 1. Confusion Matrix
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 0])
axes[0, 0].set_title('Confusion Matrix - Optimized Model', fontsize=12, fontweight='bold')
axes[0, 0].set_ylabel('Actual')
axes[0, 0].set_xlabel('Predicted')

# 2. ROC Curve Comparison
fpr_basic, tpr_basic, _ = roc_curve(y_test, y_pred_proba_basic)
fpr_opt, tpr_opt, _ = roc_curve(y_test, y_pred_proba_opt)

axes[0, 1].plot(fpr_basic, tpr_basic, label=f'Basic RF (AUC = {roc_auc_basic:.2f})', linewidth=2)
axes[0, 1].plot(fpr_opt, tpr_opt, label=f'Optimized RF (AUC = {roc_auc_opt:.2f})', linewidth=2)
axes[0, 1].plot([0, 1], [0, 1], 'k--', label='Random Classifier')
axes[0, 1].set_xlabel('False Positive Rate')
axes[0, 1].set_ylabel('True Positive Rate')
axes[0, 1].set_title('ROC Curve Comparison', fontsize=12, fontweight='bold')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# 3. Feature Importance
top_features = feature_importance.head(10)
axes[0, 2].barh(top_features['Feature'], top_features['Importance'], color='steelblue')
axes[0, 2].set_xlabel('Importance Score')
axes[0, 2].set_title('Top 10 Feature Importance', fontsize=12, fontweight='bold')
axes[0, 2].invert_yaxis()

# 4. Model Comparison
models = ['Basic RF', 'Optimized RF']
accuracies = [accuracy_basic, accuracy_opt]
axes[1, 0].bar(models, accuracies, color=['skyblue', 'darkblue'])
axes[1, 0].set_ylabel('Accuracy')
axes[1, 0].set_title('Model Accuracy Comparison', fontsize=12, fontweight='bold')
axes[1, 0].set_ylim([min(accuracies) - 0.05, 1.0])
for i, v in enumerate(accuracies):
    axes[1, 0].text(i, v + 0.01, f'{v:.4f}', ha='center', fontweight='bold')

# 5. Cross-Validation Scores
axes[1, 1].plot(range(1, 6), cv_scores, marker='o', linewidth=2, markersize=8)
axes[1, 1].axhline(y=cv_scores.mean(), color='r', linestyle='--', label=f'Mean: {cv_scores.mean():.4f}')
axes[1, 1].set_xlabel('Fold')
axes[1, 1].set_ylabel('Accuracy')
axes[1, 1].set_title('Cross-Validation Scores', fontsize=12, fontweight='bold')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

# 6. Prediction Distribution
axes[1, 2].hist([y_pred_proba_opt[y_test == 0], y_pred_proba_opt[y_test == 1]], 
                bins=20, label=['Rejected', 'Approved'], alpha=0.7)
axes[1, 2].set_xlabel('Prediction Probability')
axes[1, 2].set_ylabel('Frequency')
axes[1, 2].set_title('Prediction Probability Distribution', fontsize=12, fontweight='bold')
axes[1, 2].legend()
axes[1, 2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('loan_prediction_random_forest.png', dpi=300, bbox_inches='tight')
print("\n✓ Visualization saved as 'loan_prediction_random_forest.png'")
plt.show()

# Step 15: Save Model (Optional)
import pickle

with open('rf_loan_model.pkl', 'wb') as f:
    pickle.dump(rf_optimized, f)
    
with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

print("\n✓ Model saved as 'rf_loan_model.pkl'")
print("✓ Scaler saved as 'scaler.pkl'")

# Step 16: Prediction Function
def predict_new_loan(model, scaler, sample_data):
    """Predict loan approval for new applicant"""
    prediction = model.predict(sample_data)
    probability = model.predict_proba(sample_data)
    
    result = "APPROVED ✓" if prediction[0] == 1 else "REJECTED ✗"
    confidence = probability[0][prediction[0]] * 100
    
    return result, confidence, probability[0]

# Example prediction
print("\n" + "="*60)
print("SAMPLE PREDICTION")
print("="*60)

sample = X_test.iloc[0:1]
result, confidence, proba = predict_new_loan(rf_optimized, scaler, sample)

print(f"\nLoan Application Status: {result}")
print(f"Confidence: {confidence:.2f}%")
print(f"Probability [Rejected, Approved]: [{proba[0]:.4f}, {proba[1]:.4f}]")

print("\n" + "="*60)
print("RANDOM FOREST MODEL TRAINING COMPLETED SUCCESSFULLY!")
print("="*60)
print(f"\n✓ Final Model Accuracy: {accuracy_opt:.4f}")
print(f"✓ Final Model ROC-AUC: {roc_auc_opt:.4f}")
print(f"✓ Model saved and ready for deployment!")
print("="*60)