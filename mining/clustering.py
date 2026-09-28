import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.database import run_query

def run_kmeans_clustering(n_clusters=3):
    """Clusters customers based on Total Spending, Purchase Frequency, and Average Order Value using K-Means."""
    query = """
    SELECT 
        c.customer_id,
        c.customer_name,
        c.city,
        COUNT(f.sale_id) AS purchase_frequency,
        SUM(f.sales_amount) AS total_spending,
        AVG(f.sales_amount) AS avg_order_value
    FROM dim_customer c
    JOIN fact_sales f ON c.customer_id = f.customer_id
    GROUP BY c.customer_id, c.customer_name, c.city;
    """
    df = run_query(query)

    if df.empty or len(df) < n_clusters:
        return {"error": "Insufficient customer data available for clustering."}

    features = ['total_spending', 'purchase_frequency', 'avg_order_value']
    X = df[features]

    # Standardize features for K-Means distance calculations
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df['cluster'] = kmeans.fit_predict(X_scaled)

    # Rank clusters by average total spending to assign meaningful descriptive labels
    cluster_spend = df.groupby('cluster')['total_spending'].mean().sort_values(ascending=False)
    rank_map = {cluster_id: rank for rank, cluster_id in enumerate(cluster_spend.index)}

    # Map rank to descriptive names
    label_names = {0: "High Value", 1: "Frequent / Medium Value", 2: "Low Value"}
    df['cluster_label'] = df['cluster'].map(lambda c: label_names.get(rank_map[c], f"Cluster {c}"))

    return {
        "df": df,
        "features": features,
        "kmeans": kmeans,
        "scaler": scaler,
        "cluster_centers": kmeans.cluster_centers_
    }
