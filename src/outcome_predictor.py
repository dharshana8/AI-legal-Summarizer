import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

def remove_conclusion(text):
    """
    Removes the last 20% of the text to prevent data leakage,
    since the outcome (labels) are typically found there.
    """
    if pd.isna(text):
        return ""
    words = text.split()
    cutoff = int(len(words) * 0.8)
    return " ".join(words[:cutoff])

def train_predictor(data_path):
    print(f"Loading data from {data_path}...")
    df = pd.read_csv(data_path)
    
    # Filter out Unknown outcomes
    df = df[df['outcome'].isin(['Allowed', 'Dismissed'])]
    print(f"Using {len(df)} records for training (Allowed/Dismissed).")
    
    if len(df) < 10:
        print("Not enough data to train. Need at least 10 records.")
        return

    print("Preprocessing text (removing conclusions to prevent leakage)...")
    df['training_text'] = df['text'].apply(remove_conclusion)
    
    X = df['training_text']
    y = df['outcome']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Extracting TF-IDF features...")
    vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    
    print("Training Random Forest Classifier...")
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train_vec, y_train)
    
    print("Evaluating model...")
    y_pred = clf.predict(X_test_vec)
    
    print("\n--- Classification Report ---")
    print(classification_report(y_test, y_pred))
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    
    return clf, vectorizer

if __name__ == "__main__":
    data_file = r"d:\ML project\processed_data.csv"
    train_predictor(data_file)
