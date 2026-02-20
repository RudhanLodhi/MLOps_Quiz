import os
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer

def load_and_process_dataset():
    print("Loading diabetes dataset from sklearn...")
    diabetes = load_diabetes(as_frame=True)
    X = diabetes.data
    y = diabetes.target
    
    print(f"Missing values per feature:\n{X.isnull().sum()}")
    
    print("\nHandling missing values using mean imputation...")
    imputer = SimpleImputer(strategy='mean')
    X_imputed = pd.DataFrame(
        imputer.fit_transform(X),
        columns=X.columns,
        index=X.index
    )
    
    print(f"Missing values after imputation: {X_imputed.isnull().sum().sum()}")
    
    print("\nSplitting data into train/test sets (80/20)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X_imputed, y, test_size=0.2, random_state=42
    )
    
    print(f"Train set size: {X_train.shape[0]}")
    print(f"Test set size: {X_test.shape[0]}")
    
    processed_dir = os.path.join('data', 'processed')
    os.makedirs(processed_dir, exist_ok=True)
    
    print(f"\nSaving processed data to {processed_dir}...")
    
    X_train.to_csv(os.path.join(processed_dir, 'X_train.csv'), index=False)
    X_test.to_csv(os.path.join(processed_dir, 'X_test.csv'), index=False)
    y_train.to_csv(os.path.join(processed_dir, 'y_train.csv'), index=False, header=True)
    y_test.to_csv(os.path.join(processed_dir, 'y_test.csv'), index=False, header=True)
    
    print("\n✓ Data processing complete!")
    print(f"Saved files:")
    print(f"  - X_train.csv, X_test.csv")
    print(f"  - y_train.csv, y_test.csv")
    
    return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_and_process_dataset()
