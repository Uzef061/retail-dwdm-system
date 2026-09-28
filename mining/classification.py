import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import sys
import os

# Add parent dir to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.database import run_query

def train_decision_tree():
    """Extracts customer aggregated features from the warehouse, trains a Decision Tree,
    and returns model performance metrics alongside trained classifier."""
    query = """
    SELECT 
        c.customer_id,
        c.customer_name,
        c.age,
        COUNT(f.sale_id) AS purchase_frequency,
        SUM(f.sales_amount) AS total_spending,
        AVG(f.sales_amount) AS avg_order_value
    FROM dim_customer c
    JOIN fact_sales f ON c.customer_id = f.customer_id
    GROUP BY c.customer_id, c.customer_name, c.age;
    """
    df = run_query(query)

    if df.empty:
        return None

    # Binary target classification: High Value (1) if Total Spending > Median Spending
    median_spend = df['total_spending'].median()
    df['is_high_value'] = (df['total_spending'] > median_spend).astype(int)
    df['customer_type'] = df['is_high_value'].map({1: 'High Value', 0: 'Regular'})

    features = ['total_spending', 'purchase_frequency', 'avg_order_value', 'age']
    X = df[features]
    y = df['is_high_value']

    # Train / Test split (80/20)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    model = DecisionTreeClassifier(max_depth=3, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    return {
        "df": df,
        "features": features,
        "model": model,
        "accuracy": accuracy,
        "confusion_matrix": cm,
        "X_train_len": len(X_train),
        "X_test_len": len(X_test),
        "median_threshold": median_spend
    }

def predict_customer_value(model, spending, frequency, aov, age):
    """Predict customer class for user inputs."""
    input_data = pd.DataFrame([[spending, frequency, aov, age]], 
                              columns=['total_spending', 'purchase_frequency', 'avg_order_value', 'age'])
    pred = model.predict(input_data)[0]
    return "High Value" if pred == 1 else "Regular"
