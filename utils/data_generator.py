import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DATA_PATH = os.path.join(BASE_DIR, "data", "raw_retail_data.csv")

def generate_dummy_data():
    """Generates realistic retail sales dataset (~50 transactions) with co-occurrence patterns."""
    os.makedirs(os.path.dirname(RAW_DATA_PATH), exist_ok=True)
    
    # 12 Customers (High Value & Regular mixes)
    customers = [
        {"customer_id": 101, "customer_name": "Aarav Sharma", "gender": "Male", "age": 28, "city": "Hyderabad"},
        {"customer_id": 102, "customer_name": "Priya Patel", "gender": "Female", "age": 34, "city": "Bangalore"},
        {"customer_id": 103, "customer_name": "Rohan Verma", "gender": "Male", "age": 45, "city": "Mumbai"},
        {"customer_id": 104, "customer_name": "Sneha Reddy", "gender": "Female", "age": 29, "city": "Hyderabad"},
        {"customer_id": 105, "customer_name": "Vikram Singh", "gender": "Male", "age": 52, "city": "Delhi"},
        {"customer_id": 106, "customer_name": "Ananya Roy", "gender": "Female", "age": 23, "city": "Bangalore"},
        {"customer_id": 107, "customer_name": "Karan Malhotra", "gender": "Male", "age": 39, "city": "Mumbai"},
        {"customer_id": 108, "customer_name": "Diya Joshi", "gender": "Female", "age": 31, "city": "Hyderabad"},
        {"customer_id": 109, "customer_name": "Rahul Kumar", "gender": "Male", "age": 26, "city": "Delhi"},
        {"customer_id": 110, "customer_name": "Meera Nair", "gender": "Female", "age": 41, "city": "Bangalore"},
        {"customer_id": 111, "customer_name": "Aditya Rao", "gender": "Male", "age": 36, "city": "Hyderabad"},
        {"customer_id": 112, "customer_name": "Kavya Gupta", "gender": "Female", "age": 27, "city": "Delhi"}
    ]
    
    # 12 Products across 4 Categories
    products = [
        {"product_id": 201, "product_name": "Laptop", "category": "Electronics", "unit_price": 65000.0},
        {"product_id": 202, "product_name": "Wireless Mouse", "category": "Electronics", "unit_price": 1200.0},
        {"product_id": 203, "product_name": "Mechanical Keyboard", "category": "Electronics", "unit_price": 3500.0},
        {"product_id": 204, "product_name": "Noise Cancelling Headphones", "category": "Electronics", "unit_price": 8500.0},
        {"product_id": 205, "product_name": "Denim Jacket", "category": "Clothing", "unit_price": 2800.0},
        {"product_id": 206, "product_name": "Slim Fit Jeans", "category": "Clothing", "unit_price": 2200.0},
        {"product_id": 207, "product_name": "Cotton T-Shirt", "category": "Clothing", "unit_price": 800.0},
        {"product_id": 208, "product_name": "Coffee Maker", "category": "Home & Kitchen", "unit_price": 4500.0},
        {"product_id": 209, "product_name": "Ceramic Mug Set", "category": "Home & Kitchen", "unit_price": 600.0},
        {"product_id": 210, "product_name": "Non-Stick Frying Pan", "category": "Home & Kitchen", "unit_price": 1500.0},
        {"product_id": 211, "product_name": "Data Mining Textbook", "category": "Books", "unit_price": 950.0},
        {"product_id": 212, "product_name": "Python Programming Handbook", "category": "Books", "unit_price": 750.0}
    ]
    
    # Stores
    stores = [
        {"store_id": 301, "store_name": "Metro Mega Retail", "store_city": "Hyderabad"},
        {"store_id": 302, "store_name": "Central Retail Hub", "store_city": "Bangalore"},
        {"store_id": 303, "store_name": "Apex City Store", "store_city": "Mumbai"},
        {"store_id": 304, "store_name": "Capital Plaza Store", "store_city": "Delhi"}
    ]

    # Map lookups
    cust_dict = {c["customer_id"]: c for c in customers}
    prod_dict = {p["product_id"]: p for p in products}
    store_dict = {s["store_id"]: s for s in stores}

    # ~50 Transactions structured with co-occurrences (e.g. Laptop + Wireless Mouse, Denim Jacket + Slim Fit Jeans, etc.)
    # Transaction format: (transaction_id, date, customer_id, product_id, store_id, quantity)
    transactions = [
        # Bundle 1: Electronics (Laptop + Mouse + Keyboard)
        (1, "2026-01-10", 101, 201, 301, 1),
        (1, "2026-01-10", 101, 202, 301, 1),
        (2, "2026-01-12", 103, 201, 303, 1),
        (2, "2026-01-12", 103, 202, 303, 1),
        (2, "2026-01-12", 103, 203, 303, 1),
        (3, "2026-01-18", 105, 201, 304, 1),
        (3, "2026-01-18", 105, 202, 304, 1),
        (4, "2026-02-01", 107, 201, 303, 1),
        (4, "2026-02-01", 107, 202, 303, 1),
        (4, "2026-02-01", 107, 204, 303, 1),
        
        # Bundle 2: Headphones + Keyboard
        (5, "2026-02-05", 102, 203, 302, 1),
        (5, "2026-02-05", 102, 204, 302, 1),
        (6, "2026-02-14", 104, 203, 301, 1),
        (6, "2026-02-14", 104, 204, 301, 1),
        (7, "2026-02-20", 110, 203, 302, 1),
        (7, "2026-02-20", 110, 204, 302, 1),

        # Bundle 3: Clothing (Denim Jacket + Slim Fit Jeans + T-Shirt)
        (8, "2026-03-02", 106, 205, 302, 1),
        (8, "2026-03-02", 106, 206, 302, 1),
        (9, "2026-03-11", 108, 205, 301, 1),
        (9, "2026-03-11", 108, 206, 301, 1),
        (9, "2026-03-11", 108, 207, 301, 2),
        (10, "2026-03-15", 112, 205, 304, 1),
        (10, "2026-03-15", 112, 206, 304, 1),
        (11, "2026-03-22", 109, 206, 304, 2),
        (11, "2026-03-22", 109, 207, 304, 1),

        # Bundle 4: Home & Kitchen (Coffee Maker + Ceramic Mug Set)
        (12, "2026-04-05", 101, 208, 301, 1),
        (12, "2026-04-05", 101, 209, 301, 1),
        (13, "2026-04-12", 103, 208, 303, 1),
        (13, "2026-04-12", 103, 209, 303, 1),
        (14, "2026-04-18", 105, 208, 304, 1),
        (14, "2026-04-18", 105, 209, 304, 1),
        (14, "2026-04-18", 105, 210, 304, 1),
        (15, "2026-04-25", 107, 209, 303, 2),
        (15, "2026-04-25", 107, 210, 303, 1),

        # Bundle 5: Books (Data Mining + Python Handbook)
        (16, "2026-05-03", 104, 211, 301, 1),
        (16, "2026-05-03", 104, 212, 301, 1),
        (17, "2026-05-10", 106, 211, 302, 1),
        (17, "2026-05-10", 106, 212, 301, 1),
        (18, "2026-05-21", 111, 211, 301, 1),
        (18, "2026-05-21", 111, 212, 301, 1),
        (19, "2026-06-04", 102, 202, 302, 1),
        (19, "2026-06-04", 102, 203, 302, 1),

        # High Spending repetitions
        (20, "2026-06-15", 101, 204, 301, 1),
        (21, "2026-06-28", 103, 204, 303, 1),
        (22, "2026-07-08", 105, 203, 304, 1),
        (23, "2026-07-19", 107, 205, 303, 1),
        (24, "2026-07-29", 101, 206, 301, 1),
        (25, "2026-08-04", 103, 207, 303, 2),
        (26, "2026-08-14", 108, 208, 301, 1),
        (27, "2026-08-22", 110, 209, 302, 1),
        (28, "2026-08-28", 105, 202, 304, 1)
    ]

    rows = []
    for tx in transactions:
        tx_id, dt, cid, pid, sid, qty = tx
        c = cust_dict[cid]
        p = prod_dict[pid]
        s = store_dict[sid]
        
        rows.append({
            "transaction_id": tx_id,
            "date": dt,
            "customer_id": cid,
            "customer_name": c["customer_name"],
            "gender": c["gender"],
            "age": c["age"],
            "city": c["city"],
            "product_id": pid,
            "product_name": p["product_name"],
            "category": p["category"],
            "unit_price": p["unit_price"],
            "store_id": sid,
            "store_name": s["store_name"],
            "store_city": s["store_city"],
            "quantity": qty
        })
        
    df = pd.DataFrame(rows)

    # Introduce 2 intentional duplicates & 2 rows with missing fields to demonstrate Preprocessing & ETL cleaning!
    # Duplicate row
    dup_row_1 = df.iloc[0].copy()
    dup_row_2 = df.iloc[5].copy()
    
    # Missing value rows
    missing_row_1 = df.iloc[10].copy()
    missing_row_1["city"] = None
    
    missing_row_2 = df.iloc[15].copy()
    missing_row_2["store_name"] = None

    df = pd.concat([df, pd.DataFrame([dup_row_1, dup_row_2, missing_row_1, missing_row_2])], ignore_index=True)

    df.to_csv(RAW_DATA_PATH, index=False)
    return RAW_DATA_PATH

if __name__ == "__main__":
    generate_dummy_data()
    print("Dummy dataset successfully generated.")
