import os
import pandas as pd
import sqlite3
from datetime import datetime
import sys

# Add parent directory to path to allow importing utils
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.database import get_connection, init_db
from utils.data_generator import generate_dummy_data

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DATA_PATH = os.path.join(BASE_DIR, "data", "raw_retail_data.csv")
CLEANED_DATA_PATH = os.path.join(BASE_DIR, "data", "cleaned_retail_data.csv")

def run_etl():
    """Executes the Extract, Transform, and Load (ETL) pipeline into the SQLite Star Schema."""
    # Ensure raw dataset exists
    if not os.path.exists(RAW_DATA_PATH):
        generate_dummy_data()

    # 1. EXTRACT
    raw_df = pd.read_csv(RAW_DATA_PATH)
    raw_records_count = len(raw_df)

    required_columns = {
        "date", "customer_id", "customer_name", "gender", "age", "city",
        "product_id", "product_name", "category", "unit_price",
        "store_id", "store_name", "store_city", "quantity"
    }
    missing_columns = sorted(required_columns.difference(raw_df.columns))
    if missing_columns:
        raise ValueError(f"Raw dataset is missing required columns: {', '.join(missing_columns)}")
    if raw_df.empty:
        raise ValueError("Raw dataset contains no transactions.")

    # 2. TRANSFORM
    # Count missing values before handling
    missing_count = raw_df.isnull().sum().sum()

    # Handle missing values
    df = raw_df.copy()
    if 'city' in df.columns:
        df['city'] = df['city'].fillna('Hyderabad')
    if 'store_name' in df.columns:
        df['store_name'] = df['store_name'].fillna('Metro Mega Retail')

    # Identify and remove duplicate records
    duplicates_count = df.duplicated().sum()
    df = df.drop_duplicates().reset_index(drop=True)

    # Data type conversions and validation
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    numeric_columns = ['customer_id', 'age', 'product_id', 'unit_price', 'store_id', 'quantity']
    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors='coerce')

    required_values = ['date', 'customer_id', 'customer_name', 'product_id',
                       'product_name', 'category', 'unit_price', 'store_id',
                       'store_name', 'store_city', 'quantity']
    invalid_rows = df[required_values].isnull().any(axis=1)
    if invalid_rows.any():
        raise ValueError(
            f"Dataset contains {int(invalid_rows.sum())} row(s) with missing or invalid required values."
        )
    if (df['quantity'] <= 0).any():
        raise ValueError("Quantity must be greater than zero for every transaction.")
    if (df['unit_price'] < 0).any():
        raise ValueError("Unit price cannot be negative.")

    df['customer_id'] = df['customer_id'].astype(int)
    df['age'] = df['age'].fillna(0).astype(int)
    df['product_id'] = df['product_id'].astype(int)
    df['store_id'] = df['store_id'].astype(int)
    df['quantity'] = df['quantity'].astype(int)
    df['unit_price'] = df['unit_price'].astype(float)

    # Compute sales amount (Quantity * Unit Price)
    df['sales_amount'] = df['quantity'] * df['unit_price']

    # Date dimension features
    df['day'] = df['date'].dt.day
    df['month'] = df['date'].dt.month
    df['quarter'] = df['date'].dt.quarter
    df['year'] = df['date'].dt.year
    df['date_str'] = df['date'].dt.strftime('%Y-%m-%d')

    cleaned_records_count = len(df)
    
    # 3. LOAD into Data Warehouse (SQLite Star Schema)
    init_db()
    conn = get_connection()
    cursor = conn.cursor()

    try:
        # Clear existing tables to ensure idempotent load
        cursor.execute("DELETE FROM fact_sales;")
        cursor.execute("DELETE FROM dim_date;")
        cursor.execute("DELETE FROM dim_customer;")
        cursor.execute("DELETE FROM dim_product;")
        cursor.execute("DELETE FROM dim_store;")

        # Populate dim_date
        unique_dates = df[['date_str', 'day', 'month', 'quarter', 'year']].drop_duplicates().reset_index(drop=True)
        unique_dates['date_id'] = range(1, len(unique_dates) + 1)
        for _, row in unique_dates.iterrows():
            cursor.execute("""
                INSERT INTO dim_date (date_id, date, day, month, quarter, year)
                VALUES (?, ?, ?, ?, ?, ?);
            """, (int(row['date_id']), str(row['date_str']), int(row['day']), int(row['month']), int(row['quarter']), int(row['year'])))

        date_map = dict(zip(unique_dates['date_str'], unique_dates['date_id']))

        # Populate dim_customer
        unique_customers = df[['customer_id', 'customer_name', 'gender', 'age', 'city']].drop_duplicates(subset=['customer_id'])
        for _, row in unique_customers.iterrows():
            cursor.execute("""
                INSERT INTO dim_customer (customer_id, customer_name, gender, age, city)
                VALUES (?, ?, ?, ?, ?);
            """, (int(row['customer_id']), str(row['customer_name']), str(row['gender']), int(row['age']), str(row['city'])))

        # Populate dim_product
        unique_products = df[['product_id', 'product_name', 'category', 'unit_price']].drop_duplicates(subset=['product_id'])
        for _, row in unique_products.iterrows():
            cursor.execute("""
                INSERT INTO dim_product (product_id, product_name, category, unit_price)
                VALUES (?, ?, ?, ?);
            """, (int(row['product_id']), str(row['product_name']), str(row['category']), float(row['unit_price'])))

        # Populate dim_store
        unique_stores = df[['store_id', 'store_name', 'store_city']].drop_duplicates(subset=['store_id'])
        for _, row in unique_stores.iterrows():
            cursor.execute("""
                INSERT INTO dim_store (store_id, store_name, city)
                VALUES (?, ?, ?);
            """, (int(row['store_id']), str(row['store_name']), str(row['store_city'])))

        # Populate fact_sales
        fact_count = 0
        for _, row in df.iterrows():
            date_id = date_map[row['date_str']]
            cursor.execute("""
                INSERT INTO fact_sales (date_id, customer_id, product_id, store_id, quantity, unit_price, sales_amount)
                VALUES (?, ?, ?, ?, ?, ?, ?);
            """, (
                date_id,
                int(row['customer_id']),
                int(row['product_id']),
                int(row['store_id']),
                int(row['quantity']),
                float(row['unit_price']),
                float(row['sales_amount'])
            ))
            fact_count += 1

        conn.commit()

    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

    # Publish the cleaned extract only after the warehouse transaction succeeds.
    df.to_csv(CLEANED_DATA_PATH, index=False)

    etl_metrics = {
        "raw_records": raw_records_count,
        "cleaned_records": cleaned_records_count,
        "duplicates_removed": duplicates_count,
        "missing_values_handled": missing_count,
        "warehouse_records_loaded": fact_count
    }

    return etl_metrics

if __name__ == "__main__":
    metrics = run_etl()
    print("ETL Pipeline Executed Successfully!")
    print(metrics)
