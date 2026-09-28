# Retail Sales, Data Warehouse & Customer Behaviour Mining System

An educational BTech CSE mini-project demonstrating the complete **Data Warehousing and Data Mining (DWDM)** workflow using Python, Streamlit, SQLite, Pandas, Plotly, Scikit-learn, and MLxtend.

---

## 1. Project Overview
This project provides a lightweight, fully local analytics platform that transforms raw retail transactions into actionable business insights. It demonstrates:
- **Raw Data Preprocessing & ETL**: Extracting raw CSV, handling missing/duplicate data, calculating metrics, and loading to a SQLite Star Schema Data Warehouse.
- **Star Schema Dimensional Modeling**: Fact table (`fact_sales`) joined with 4 Dimension tables (`dim_date`, `dim_customer`, `dim_product`, `dim_store`).
- **OLAP Analysis Engine**: Interactive Roll-up, Drill-down, Slice, Dice, and Pivot operations.
- **Data Mining Algorithms**:
  - **Decision Tree Classification**: Predict High Value vs Regular customers.
  - **Apriori Association Rule Mining**: Market Basket Analysis using Support, Confidence, and Lift.
  - **K-Means Customer Segmentation**: Cluster customers into 3 behavioral segments.

---

## 2. Project Architecture

```
Raw Retail CSV Data
       │
       ▼
ETL Transformation Engine (Clean Nulls / Drop Duplicates / Calculate Sales Amount)
       │
       ▼
SQLite Data Warehouse (Star Schema Architecture)
       │
 ┌─────┴─────────────────────────┬────────────────────────┐
 ▼                               ▼                        ▼
Dashboard KPIs & Charts      OLAP Analysis Engine     Data Mining Engine
(Sales by Month/Category)   (Roll-up, Drill-down,    (Decision Tree, Apriori,
                             Slice, Dice, Pivot)      K-Means Clustering)
```

---

## 3. Database Schema (Star Schema)

### FACT TABLE: `fact_sales`
- `sale_id` (PRIMARY KEY)
- `date_id` (FOREIGN KEY -> `dim_date`)
- `customer_id` (FOREIGN KEY -> `dim_customer`)
- `product_id` (FOREIGN KEY -> `dim_product`)
- `store_id` (FOREIGN KEY -> `dim_store`)
- `quantity`
- `unit_price`
- `sales_amount`

### DIMENSION TABLES:
- **`dim_date`**: `date_id`, `date`, `day`, `month`, `quarter`, `year`
- **`dim_customer`**: `customer_id`, `customer_name`, `gender`, `age`, `city`
- **`dim_product`**: `product_id`, `product_name`, `category`, `unit_price`
- **`dim_store`**: `store_id`, `store_name`, `city`

---

## 4. Technology Stack
- **Python**: Core programming language
- **Streamlit**: Web dashboard UI framework
- **SQLite**: Local relational Data Warehouse engine
- **Pandas**: Data manipulation & ETL processing
- **Plotly**: Dynamic data visualizations & charts
- **Scikit-learn**: Decision Tree classification & K-Means clustering
- **MLxtend**: Apriori association rule mining

---

## 5. How to Run the Application

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Launch Streamlit Application
```bash
streamlit run app.py
```

---

## 6. DWDM Viva Presentation Guide (5-Minute Walkthrough)
1. **Dashboard**: Show retail KPIs (Revenue, Transactions, Customers, Products) and top category/product charts.
2. **Data Preprocessing**: Demonstrate raw data ingestion, missing value imputation, duplicate removal, and ETL metrics.
3. **Data Warehouse**: Explain Star Schema, Fact Table vs Dimension Tables.
4. **OLAP Analysis**:
   - **Roll-up**: Aggregate sales from Daily ➔ Monthly ➔ Quarterly ➔ Yearly.
   - **Drill-down**: Navigate from Year ➔ Quarter ➔ Month ➔ Daily transactions.
   - **Slice**: Filter cube on single dimension (Category = Electronics).
   - **Dice**: Filter cube on multi-dimensions (Year = 2026, Category = Electronics, City = Hyderabad).
   - **Pivot**: Display cross-tab matrix (City vs Category).
5. **Data Mining**:
   - **Decision Tree**: Train model, show accuracy/confusion matrix, predict live customer class.
   - **Apriori**: Show product rules (Laptop ➔ Wireless Mouse) with Support, Confidence, Lift.
   - **K-Means**: Visualize 3 customer clusters (High Value, Medium Value, Low Value).
