import os
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import pickle

def train_model():
    print("Loading processed data from data/processed/...")
    
    X_train = pd.read_csv('data/processed/X_train.csv')
    X_test = pd.read_csv('data/processed/X_test.csv')
    y_train = pd.read_csv('data/processed/y_train.csv').squeeze()
    y_test = pd.read_csv('data/processed/y_test.csv').squeeze()
    
    print(f"Train set size: {X_train.shape[0]} samples, {X_train.shape[1]} features")
    print(f"Test set size: {X_test.shape[0]} samples")
    
    median_train = y_train.median()
    y_train_binary = (y_train > median_train).astype(int)
    y_test_binary = (y_test > median_train).astype(int)
    
    print(f"\nConverted to binary classification (threshold: {median_train:.2f})")
    print(f"Train class distribution: {y_train_binary.value_counts().to_dict()}")
    print(f"Test class distribution: {y_test_binary.value_counts().to_dict()}")
    
    # Train Logistic Regression model
    print("\nTraining Logistic Regression model...")
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train, y_train_binary)
    
    # Make predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    # Calculate accuracy
    train_accuracy = accuracy_score(y_train_binary, y_train_pred)
    test_accuracy = accuracy_score(y_test_binary, y_test_pred)
    
    print("\n" + "="*50)
    print("MODEL PERFORMANCE")
    print("="*50)
    print(f"Training Accuracy: {train_accuracy:.4f} ({train_accuracy*100:.2f}%)")
    print(f"Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
    print("="*50)
    
    print("\nClassification Report (Test Set):")
    print(classification_report(y_test_binary, y_test_pred, 
                                target_names=['Low Risk', 'High Risk']))
    
    # Create models directory if it doesn't exist
    models_dir = 'models'
    os.makedirs(models_dir, exist_ok=True)
    
    # Save the model
    model_path = os.path.join(models_dir, 'logistic_regression_model.pkl')
    print(f"\nSaving model to {model_path}...")
    
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    
    # Save model metadata
    metadata = {
        'model_type': 'LogisticRegression',
        'train_accuracy': train_accuracy,
        'test_accuracy': test_accuracy,
        'threshold': median_train,
        'features': list(X_train.columns),
        'n_features': X_train.shape[1]
    }
    
    metadata_path = os.path.join(models_dir, 'model_metadata.pkl')
    with open(metadata_path, 'wb') as f:
        pickle.dump(metadata, f)
    print(f"THIS IS THE CHANGE")
    print(f"✓ Model saved successfully!")
    print(f"✓ Model metadata saved to {metadata_path}")
    
    return model, train_accuracy, test_accuracy

if __name__ == "__main__":
    train_model()
