import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.database import run_query

def run_apriori(min_support=0.08, min_confidence=0.5):
    """Executes Market Basket Analysis using Apriori algorithm on retail sales data."""
    query = """
    SELECT 
        f.customer_id || '_' || d.date AS transaction_id,
        p.product_name
    FROM fact_sales f
    JOIN dim_date d ON f.date_id = d.date_id
    JOIN dim_product p ON f.product_id = p.product_id;
    """
    df = run_query(query)

    if df.empty:
        return {"error": "No transaction data available in warehouse."}

    # One-hot encode transactions
    basket = (df.groupby(['transaction_id', 'product_name'])['product_name']
              .count().unstack().reset_index().fillna(0)
              .set_index('transaction_id'))
    
    # Convert quantities to binary boolean values
    basket_sets = basket.map(lambda x: True if x > 0 else False)

    try:
        frequent_itemsets = apriori(basket_sets, min_support=min_support, use_colnames=True)
        if frequent_itemsets.empty:
            return {"error": f"No frequent itemsets found with minimum support threshold = {min_support:.2f}. Try lowering the support slider."}

        rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=min_confidence)
        if rules.empty:
            return {
                "frequent_itemsets": frequent_itemsets,
                "error": f"Frequent itemsets found, but no association rules satisfied minimum confidence threshold = {min_confidence:.2f}. Try lowering the confidence slider."
            }

        # Format rules for presentation
        rules['antecedents_str'] = rules['antecedents'].apply(lambda x: ', '.join(list(x)))
        rules['consequents_str'] = rules['consequents'].apply(lambda x: ', '.join(list(x)))
        
        # Round metrics for presentation
        rules['support'] = rules['support'].round(3)
        rules['confidence'] = rules['confidence'].round(3)
        rules['lift'] = rules['lift'].round(3)

        return {
            "frequent_itemsets": frequent_itemsets,
            "rules": rules,
            "basket_count": len(basket_sets)
        }

    except Exception as e:
        return {"error": f"An error occurred while generating association rules: {str(e)}"}
