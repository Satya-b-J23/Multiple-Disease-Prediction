import pandas as pd
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn import svm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

# --- CONFIGURATION ---
# Define paths
base_dir = os.path.dirname(os.path.abspath(__file__))
dataset_dir = os.path.join(base_dir, 'datasets')
model_dir = os.path.join(base_dir, 'saved_models')

# Ensure saved_models folder exists
os.makedirs(model_dir, exist_ok=True)

print("🚀 Starting Model Training...")

# ==========================================
# 1. TRAIN DIABETES MODEL
# ==========================================
try:
    print("\n[1/3] Training Diabetes Model...")
    
    # Load Data
    diabetes_data = pd.read_csv(os.path.join(dataset_dir, 'diabetes.csv'))
    
    # Separating data and labels
    X = diabetes_data.drop(columns='Outcome', axis=1)
    Y = diabetes_data['Outcome']
    
    # Splitting data
    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, stratify=Y, random_state=2)
    
    # Train Model (SVM - Support Vector Machine)
    classifier = svm.SVC(kernel='linear')
    classifier.fit(X_train, Y_train)
    
    # Save Model
    filename = os.path.join(model_dir, 'diabetes_model.sav')
    pickle.dump(classifier, open(filename, 'wb'))
    print(f"✅ Diabetes model saved successfully!")

except Exception as e:
    print(f"❌ Error training Diabetes model: {e}")

# ==========================================
# 2. TRAIN HEART DISEASE MODEL
# ==========================================
try:
    print("\n[2/3] Training Heart Disease Model...")
    
    # Load Data
    heart_data = pd.read_csv(os.path.join(dataset_dir, 'heart.csv'))
    
    # Separating data and labels
    X = heart_data.drop(columns='target', axis=1)
    Y = heart_data['target']
    
    # Splitting data
    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, stratify=Y, random_state=2)
    
    # Train Model (Logistic Regression)
    model = LogisticRegression(max_iter=1000) # Increased max_iter for convergence
    model.fit(X_train, Y_train)
    
    # Save Model
    filename = os.path.join(model_dir, 'heart_disease_model.sav')
    pickle.dump(model, open(filename, 'wb'))
    print(f"✅ Heart Disease model saved successfully!")

except Exception as e:
    print(f"❌ Error training Heart Disease model: {e}")

# ==========================================
# 3. TRAIN PARKINSONS MODEL
# ==========================================
try:
    print("\n[3/3] Training Parkinsons Model...")
    
    # Load Data
    parkinsons_data = pd.read_csv(os.path.join(dataset_dir, 'parkinsons.csv'))
    
    # Separating data and labels
    # 'status' is usually the target column in the parkinsons dataset
    X = parkinsons_data.drop(columns=['name', 'status'], axis=1)
    Y = parkinsons_data['status']
    
    # Standardization (Very important for Parkinsons dataset)
    scaler = StandardScaler()
    scaler.fit(X)
    X_standardized = scaler.transform(X)
    
    # Splitting data
    X_train, X_test, Y_train, Y_test = train_test_split(X_standardized, Y, test_size=0.2, random_state=2)
    
    # Train Model (SVM)
    model = svm.SVC(kernel='linear')
    model.fit(X_train, Y_train)
    
    # Save Model
    filename = os.path.join(model_dir, 'parkinsons_model.sav')
    pickle.dump(model, open(filename, 'wb'))
    print(f"✅ Parkinsons model saved successfully!")

except Exception as e:
    print(f"❌ Error training Parkinsons model: {e}")

print("\n🎉 All processes finished. Check your 'saved_models' folder.")