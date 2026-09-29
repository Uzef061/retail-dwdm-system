import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
import os
import sys

# Add directory paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)

from utils.database import get_connection, run_query, init_db
from etl.etl_pipeline import run_etl
from mining.classification import train_decision_tree, predict_customer_value
from mining.association_rules import run_apriori
from mining.clustering import run_kmeans_clustering

# Streamlit Page Configuration
st.set_page_config(
    page_title="Retail DWDM System",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS with Professional Warm Ivory / Terracotta Light Palette & Dark Mode Support
st.markdown("""
<style>
    /* CSS Custom Variables for Warm Ivory / Terracotta Light Mode & Dark Mode Overrides */
    :root {
        --bg-main: #FFF8F0;
        --card-bg: #FFFCF8;
        --card-border: #E8DCCF;
        --text-primary: #2F2925;
        --text-secondary: #6F6259;
        --text-muted: #8C7D73;
        --accent-primary: #C96A3D;
        --accent-secondary: #D99A3D;
        --banner-bg: #F9F1E8;
        --banner-text: #2F2925;
        --banner-border: #E8DCCF;
        --info-bg: #FDF4EC;
        --info-text: #7C3A1D;
        --info-border: #C96A3D;
        --schema-bg: #FFFCF8;
        --schema-border: #E8DCCF;
        --schema-text: #2F2925;
        --schema-fact-bg: #C96A3D;
        --schema-fact-text: #FFFFFF;
        --dm-box-bg: #F9F1E8;
        --dm-box-border: #E8DCCF;
        --btn-primary-bg: #C96A3D;
        --btn-primary-text: #FFFFFF;
        --btn-primary-hover: #B5592E;
    }

    /* Media Query System Dark Mode Overrides */
    @media (prefers-color-scheme: dark) {
        :root {
            --bg-main: #0F172A;
            --card-bg: #1E293B;
            --card-border: #334155;
            --text-primary: #F8FAFC;
            --text-secondary: #CBD5E1;
            --text-muted: #94A3B8;
            --accent-primary: #E07A4F;
            --accent-secondary: #EAA84E;
            --banner-bg: #1E293B;
            --banner-text: #E2E8F0;
            --banner-border: #334155;
            --info-bg: #1E293B;
            --info-text: #FFD8C2;
            --info-border: #E07A4F;
            --schema-bg: #1E293B;
            --schema-border: #334155;
            --schema-text: #F8FAFC;
            --schema-fact-bg: #C96A3D;
            --schema-fact-text: #FFFFFF;
            --dm-box-bg: #1E293B;
            --dm-box-border: #334155;
            --btn-primary-bg: #E07A4F;
            --btn-primary-text: #FFFFFF;
            --btn-primary-hover: #C96A3D;
        }
    }

    /* Streamlit Explicit Dark Mode Attribute Overrides */
    [data-theme="dark"], .stApp[data-theme="dark"], body[data-theme="dark"] {
        --bg-main: #0F172A;
        --card-bg: #1E293B;
        --card-border: #334155;
        --text-primary: #F8FAFC;
        --text-secondary: #CBD5E1;
        --text-muted: #94A3B8;
        --accent-primary: #E07A4F;
        --accent-secondary: #EAA84E;
        --banner-bg: #1E293B;
        --banner-text: #E2E8F0;
        --banner-border: #334155;
        --info-bg: #1E293B;
        --info-text: #FFD8C2;
        --info-border: #E07A4F;
        --schema-bg: #1E293B;
        --schema-border: #334155;
        --schema-text: #F8FAFC;
        --schema-fact-bg: #C96A3D;
        --schema-fact-text: #FFFFFF;
        --dm-box-bg: #1E293B;
        --dm-box-border: #334155;
        --btn-primary-bg: #E07A4F;
        --btn-primary-text: #FFFFFF;
        --btn-primary-hover: #C96A3D;
    }

    /* Global App Background & Base Styles */
    .stApp {
        background-color: var(--bg-main) !important;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }
    
    /* Ensure Streamlit Headings, Text & Component Labels Adapt */
    .stMarkdown, .stMarkdown p, h1, h2, h3, h4, h5, h6, label {
        color: var(--text-primary) !important;
    }
    div[data-testid="stCaptionContainer"], div[data-testid="stCaptionContainer"] p {
        color: var(--text-secondary) !important;
    }
    div[data-testid="stExpander"] details summary span {
        color: var(--text-primary) !important;
    }
    div[data-testid="stTable"] table {
        color: var(--text-primary) !important;
    }
    a {
        color: var(--accent-primary) !important;
    }

    /* Buttons Styling */
    div.stButton > button {
        background-color: var(--btn-primary-bg) !important;
        color: var(--btn-primary-text) !important;
        border: 1px solid var(--btn-primary-bg) !important;
        border-radius: 6px !important;
        font-weight: 600 !important;
        transition: all 0.15s ease-in-out !important;
    }
    div.stButton > button:hover {
        background-color: var(--btn-primary-hover) !important;
        border-color: var(--btn-primary-hover) !important;
        color: #FFFFFF !important;
    }

    /* Form Inputs, Selectboxes & Control Elements */
    div[data-baseweb="select"] > div, div[data-baseweb="input"] > div, input, textarea {
        background-color: var(--card-bg) !important;
        color: var(--text-primary) !important;
        border-color: var(--card-border) !important;
    }
    div[data-baseweb="select"] * {
        color: var(--text-primary) !important;
    }

    /* Dark Charcoal Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #26201C !important;
        border-right: 1px solid #3A322C !important;
    }
    section[data-testid="stSidebar"] * {
        color: #E8DCCF !important;
    }
    
    /* Sidebar Branding Header */
    .sidebar-header {
        text-align: center;
        padding: 10px 5px 15px 5px;
    }
    .sidebar-icon {
        font-size: 32px;
        margin-bottom: 4px;
    }
    .sidebar-title {
        font-size: 18px;
        font-weight: 800;
        color: #FFFFFF !important;
        letter-spacing: 0.5px;
        line-height: 1.2;
    }
    .sidebar-subtitle {
        font-size: 13px;
        color: #D9C8B8 !important;
        font-weight: 600;
        margin-top: 2px;
    }
    .sidebar-caption {
        font-size: 11px;
        color: #A8988A !important;
        margin-top: 3px;
        font-style: italic;
    }
    .sidebar-divider {
        border-bottom: 1px solid #3A322C;
        margin: 15px 0px 10px 0px;
    }

    /* Navigation Group Section Titles */
    div[data-testid="stRadio"] > label {
        display: none !important;
    }
    div[data-testid="stRadio"] div[role="radiogroup"] {
        gap: 4px;
    }
    div[data-testid="stRadio"] div[role="radiogroup"] > label:nth-child(1)::before {
        content: "MAIN";
        display: block;
        font-size: 11px;
        font-weight: 700;
        color: #A8988A;
        letter-spacing: 1px;
        margin-bottom: 6px;
        margin-top: 4px;
    }
    div[data-testid="stRadio"] div[role="radiogroup"] > label:nth-child(6)::before {
        content: "PROJECT";
        display: block;
        font-size: 11px;
        font-weight: 700;
        color: #A8988A;
        letter-spacing: 1px;
        margin-bottom: 6px;
        margin-top: 18px;
    }

    /* Radio Items Default & Hover Style */
    div[data-testid="stRadio"] div[role="radiogroup"] > label {
        background-color: transparent;
        padding: 9px 12px !important;
        border-radius: 6px !important;
        border-left: 4px solid transparent !important;
        color: #D9C8B8 !important;
        font-size: 14px !important;
        font-weight: 500 !important;
        transition: all 0.15s ease-in-out;
        cursor: pointer;
        margin-bottom: 2px;
    }
    div[data-testid="stRadio"] div[role="radiogroup"] > label:hover {
        background-color: #382F2A !important;
        color: #FFF8F0 !important;
    }

    /* Active Selected Radio Item */
    div[data-testid="stRadio"] div[role="radiogroup"] > label[aria-checked="true"] {
        background-color: #382F2A !important;
        border-left: 4px solid var(--accent-primary) !important;
        color: #FFFFFF !important;
        font-weight: 700 !important;
    }

    /* Hide standard radio circles */
    div[data-testid="stRadio"] div[role="radiogroup"] label input[type="radio"] {
        display: none !important;
    }
    div[data-testid="stRadio"] div[role="radiogroup"] label div[aria-hidden="true"] {
        display: none !important;
    }

    /* Sidebar Status Card */
    .status-card {
        background-color: #382F2A;
        border: 1px solid #4A3E38;
        border-radius: 8px;
        padding: 12px 14px;
        margin-top: 25px;
        margin-bottom: 8px;
    }
    .status-indicator {
        font-size: 13px;
        font-weight: 700;
        color: #10B981 !important;
        display: flex;
        align-items: center;
        gap: 8px;
    }
    .status-subtitle {
        font-size: 11px;
        color: #D9C8B8 !important;
        margin-left: 18px;
        margin-top: 2px;
    }
    .sidebar-footer-text {
        text-align: center;
        font-size: 11px;
        color: #A8988A !important;
        margin-top: 6px;
    }
    
    /* Main Content Headers */
    .page-title {
        font-size: 26px;
        font-weight: 800;
        color: var(--text-primary) !important;
        margin-bottom: 4px;
    }
    .page-subtitle {
        font-size: 14px;
        color: var(--text-secondary) !important;
        margin-bottom: 25px;
    }

    /* Theme-Aware Metric Card */
    .metric-card {
        background: var(--card-bg) !important;
        border: 1px solid var(--card-border) !important;
        border-radius: 10px;
        padding: 18px 20px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.03);
    }
    .metric-card-label {
        font-size: 12px;
        font-weight: 700;
        color: var(--text-secondary) !important;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-bottom: 6px;
    }
    .metric-card-value {
        font-size: 24px;
        font-weight: 800;
        color: var(--text-primary) !important;
    }

    /* Concept & Visual Flow Banners */
    .flow-banner {
        background-color: var(--banner-bg) !important;
        border: 1px solid var(--banner-border) !important;
        border-radius: 8px;
        padding: 12px 18px;
        font-size: 13px;
        font-weight: 600;
        color: var(--banner-text) !important;
        text-align: center;
        margin-bottom: 20px;
    }

    .info-card {
        background-color: var(--info-bg) !important;
        border-left: 4px solid var(--info-border) !important;
        border-radius: 6px;
        padding: 14px 18px;
        font-size: 13px;
        color: var(--info-text) !important;
        margin-bottom: 20px;
    }

    .dm-info-box {
        background-color: var(--dm-box-bg) !important;
        border: 1px solid var(--dm-box-border) !important;
        border-radius: 6px;
        padding: 12px;
        font-size: 13px;
        color: var(--text-primary) !important;
        margin-bottom: 15px;
    }

    /* Star Schema Card Nodes */
    .schema-node {
        background-color: var(--schema-bg) !important;
        border: 1px solid var(--schema-border) !important;
        border-radius: 8px;
        padding: 12px;
        text-align: center;
        font-size: 13px;
        color: var(--schema-text) !important;
    }
    .schema-fact {
        background-color: var(--schema-fact-bg) !important;
        color: var(--schema-fact-text) !important;
        border: 1px solid var(--schema-fact-bg) !important;
        border-radius: 8px;
        padding: 16px;
        text-align: center;
        font-size: 14px;
        font-weight: 700;
    }
    
    /* Footer */
    .app-footer {
        text-align: center;
        font-size: 12px;
        color: var(--text-muted) !important;
        padding-top: 40px;
        padding-bottom: 10px;
        border-top: 1px solid var(--card-border) !important;
        margin-top: 40px;
    }
</style>
""", unsafe_allow_html=True)

# Initialize Database & ETL on startup
@st.cache_resource
def initialize_system():
    init_db()
    metrics = run_etl()
    return metrics

etl_metrics = initialize_system()

# Helper function to apply dark/light transparent theme to Plotly charts
def apply_chart_theme(fig, height=280):
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='gray'),
        margin=dict(l=15, r=15, t=25, b=15),
        height=height
    )
    fig.update_xaxes(showgrid=True, gridcolor='rgba(128,128,128,0.15)')
    fig.update_yaxes(showgrid=True, gridcolor='rgba(128,128,128,0.15)')
    return fig

# Sidebar Header Branding
st.sidebar.markdown("""
<div class="sidebar-header">
    <div class="sidebar-icon">🛒</div>
    <div class="sidebar-title">RETAIL DWDM</div>
    <div class="sidebar-subtitle">Analytics System</div>
    <div class="sidebar-caption">Data Warehouse & Mining</div>
</div>
<div class="sidebar-divider"></div>
""", unsafe_allow_html=True)

# Navigation Radio Widget
nav_choice = st.sidebar.radio(
    "NAVIGATION",
    [
        "▣  Dashboard",
        "⇄  Data Preparation",
        "◈  Data Warehouse",
        "◫  OLAP Analysis",
        "⛏  Data Mining",
        "ⓘ  About Project"
    ]
)

# Status Card & Footer
st.sidebar.markdown("""
<div class="status-card">
    <div class="status-indicator">
        <span style="height: 8px; width: 8px; background-color: #10B981; border-radius: 50%; display: inline-block;"></span>
        System Ready
    </div>
    <div class="status-subtitle">DWDM Analytics</div>
</div>
<div class="sidebar-footer-text">
    BTech CSE • DWDM Mini Project
</div>
""", unsafe_allow_html=True)

# Helper function to query dynamic dashboard metrics
def get_dashboard_metrics():
    revenue = run_query("SELECT SUM(sales_amount) as total FROM fact_sales;")['total'].iloc[0] or 0
    transactions = run_query("SELECT COUNT(sale_id) as total FROM fact_sales;")['total'].iloc[0] or 0
    customers = run_query("SELECT COUNT(customer_id) as total FROM dim_customer;")['total'].iloc[0] or 0
    products = run_query("SELECT COUNT(product_id) as total FROM dim_product;")['total'].iloc[0] or 0

    top_cat_df = run_query("SELECT p.category, SUM(f.sales_amount) as total FROM fact_sales f JOIN dim_product p ON f.product_id = p.product_id GROUP BY p.category ORDER BY total DESC LIMIT 1;")
    top_prod_df = run_query("SELECT p.product_name, SUM(f.sales_amount) as total FROM fact_sales f JOIN dim_product p ON f.product_id = p.product_id GROUP BY p.product_name ORDER BY total DESC LIMIT 1;")
    top_cust_df = run_query("SELECT c.customer_name, SUM(f.sales_amount) as total FROM fact_sales f JOIN dim_customer c ON f.customer_id = c.customer_id GROUP BY c.customer_name ORDER BY total DESC LIMIT 1;")
    top_city_df = run_query("SELECT c.city, SUM(f.sales_amount) as total FROM fact_sales f JOIN dim_customer c ON f.customer_id = c.customer_id GROUP BY c.city ORDER BY total DESC LIMIT 1;")

    top_cat = top_cat_df.iloc[0]['category'] if not top_cat_df.empty else "N/A"
    top_prod = top_prod_df.iloc[0]['product_name'] if not top_prod_df.empty else "N/A"
    top_cust = top_cust_df.iloc[0]['customer_name'] if not top_cust_df.empty else "N/A"
    top_city = top_city_df.iloc[0]['city'] if not top_city_df.empty else "N/A"

    return revenue, transactions, customers, products, top_cat, top_prod, top_cust, top_city


# ==============================================================================
# 1. DASHBOARD PAGE
# ==============================================================================
if "Dashboard" in nav_choice:
    st.markdown('<div class="page-title">Retail Analytics Dashboard</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Executive overview of business KPIs, revenue trends, and data-driven insights from the Data Warehouse.</div>', unsafe_allow_html=True)

    rev, txs, custs, prods, top_cat, top_prod, top_cust, top_city = get_dashboard_metrics()

    # KPI Row
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(f'''
        <div class="metric-card">
            <div class="metric-card-label">TOTAL REVENUE</div>
            <div class="metric-card-value">₹{rev:,.2f}</div>
        </div>
        ''', unsafe_allow_html=True)
    with k2:
        st.markdown(f'''
        <div class="metric-card">
            <div class="metric-card-label">TRANSACTIONS</div>
            <div class="metric-card-value">{txs}</div>
        </div>
        ''', unsafe_allow_html=True)
    with k3:
        st.markdown(f'''
        <div class="metric-card">
            <div class="metric-card-label">CUSTOMERS</div>
            <div class="metric-card-value">{custs}</div>
        </div>
        ''', unsafe_allow_html=True)
    with k4:
        st.markdown(f'''
        <div class="metric-card">
            <div class="metric-card-label">PRODUCTS</div>
            <div class="metric-card-value">{prods}</div>
        </div>
        ''', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ROW 1: Monthly Trend & Category Share
    r1_col1, r1_col2 = st.columns(2)

    with r1_col1:
        st.subheader("Sales Trend by Month")
        m_sales = run_query("""
            SELECT d.month, d.year, SUM(f.sales_amount) as total_sales
            FROM fact_sales f
            JOIN dim_date d ON f.date_id = d.date_id
            GROUP BY d.year, d.month
            ORDER BY d.year, d.month;
        """)
        m_sales['Month_Year'] = m_sales.apply(lambda r: f"2026-{int(r['month']):02d}", axis=1)
        fig_m = px.line(m_sales, x='Month_Year', y='total_sales', markers=True,
                        labels={'total_sales': 'Revenue (₹)', 'Month_Year': 'Month'},
                        color_discrete_sequence=['#C96A3D'])
        apply_chart_theme(fig_m, height=280)
        st.plotly_chart(fig_m, use_container_width=True)

    with r1_col2:
        st.subheader("Revenue Share by Category")
        c_sales = run_query("""
            SELECT p.category, SUM(f.sales_amount) as total_sales
            FROM fact_sales f
            JOIN dim_product p ON f.product_id = p.product_id
            GROUP BY p.category
            ORDER BY total_sales DESC;
        """)
        fig_c = px.pie(c_sales, names='category', values='total_sales', hole=0.45,
                       color_discrete_sequence=['#C96A3D', '#D99A3D', '#7C3A1D', '#E8A87C'])
        apply_chart_theme(fig_c, height=280)
        st.plotly_chart(fig_c, use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ROW 2: Top 5 Products by Revenue
    st.subheader("Top 5 Products by Revenue")
    top5_df = run_query("""
        SELECT p.product_name, SUM(f.sales_amount) as total_sales
        FROM fact_sales f
        JOIN dim_product p ON f.product_id = p.product_id
        GROUP BY p.product_name
        ORDER BY total_sales DESC
        LIMIT 5;
    """)
    top5_display = top5_df.iloc[::-1]
    fig_top5 = px.bar(top5_display, y='product_name', x='total_sales', orientation='h',
                      labels={'total_sales': 'Total Revenue (₹)', 'product_name': 'Product'},
                      color_discrete_sequence=['#C96A3D'])
    apply_chart_theme(fig_top5, height=260)
    st.plotly_chart(fig_top5, use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ROW 3: Data-Driven Business Insights
    st.subheader("💡 Data-Driven Business Insights")
    
    apr_res = run_apriori(min_support=0.08, min_confidence=0.5)
    assoc_insight_text = "No strong association rule found with current thresholds."
    if "rules" in apr_res and not apr_res["rules"].empty:
        top_rule = apr_res["rules"].sort_values(by=['confidence', 'lift'], ascending=False).iloc[0]
        assoc_insight_text = f"**{top_rule['antecedents_str']} ➔ {top_rule['consequents_str']}**<br><span style='font-size: 12px; color: var(--text-secondary);'>Confidence: {top_rule['confidence']*100:.0f}% | Lift: {top_rule['lift']}</span>"

    km_res = run_kmeans_clustering(n_clusters=3)
    cluster_count_text = "3 customer segments identified"
    if "df" in km_res:
        cluster_count_text = f"{len(km_res['df']['cluster'].unique())} Customer Segments Identified"

    ic1, ic2, ic3, ic4 = st.columns(4)
    with ic1:
        st.markdown(f'''
        <div class="metric-card">
            <div class="metric-card-label">🏆 TOP CATEGORY</div>
            <div class="metric-card-value" style="font-size: 18px;">{top_cat}</div>
        </div>
        ''', unsafe_allow_html=True)
    with ic2:
        st.markdown(f'''
        <div class="metric-card">
            <div class="metric-card-label">⭐ TOP PRODUCT</div>
            <div class="metric-card-value" style="font-size: 18px;">{top_prod}</div>
        </div>
        ''', unsafe_allow_html=True)
    with ic3:
        st.markdown(f'''
        <div class="metric-card">
            <div class="metric-card-label">👑 TOP CUSTOMER</div>
            <div class="metric-card-value" style="font-size: 18px;">{top_cust}</div>
        </div>
        ''', unsafe_allow_html=True)
    with ic4:
        st.markdown(f'''
        <div class="metric-card">
            <div class="metric-card-label">📍 TOP CITY</div>
            <div class="metric-card-value" style="font-size: 18px;">{top_city}</div>
        </div>
        ''', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    ic5, ic6 = st.columns(2)
    with ic5:
        st.markdown(f'''
        <div class="metric-card">
            <div class="metric-card-label">🔗 STRONGEST PRODUCT ASSOCIATION</div>
            <div style="font-size: 15px; font-weight: 700; color: var(--text-primary); margin-top: 4px;">{assoc_insight_text}</div>
        </div>
        ''', unsafe_allow_html=True)
    with ic6:
        st.markdown(f'''
        <div class="metric-card">
            <div class="metric-card-label">👥 CUSTOMER SEGMENTATION</div>
            <div style="font-size: 18px; font-weight: 800; color: var(--text-primary); margin-top: 4px;">{cluster_count_text}</div>
        </div>
        ''', unsafe_allow_html=True)


# ==============================================================================
# 2. DATA PREPARATION (PREPROCESSING) PAGE
# ==============================================================================
elif "Data Preparation" in nav_choice:
    st.markdown('<div class="page-title">Data Preprocessing & ETL Pipeline</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Extract raw retail transactions, handle missing values and duplicates, and load cleaned tables into the SQLite Data Warehouse.</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="flow-banner">
        ① EXTRACT (Raw CSV) &nbsp;&nbsp;➔&nbsp;&nbsp; ② TRANSFORM (Clean + Validate + Calculate) &nbsp;&nbsp;➔&nbsp;&nbsp; ③ LOAD (SQLite Data Warehouse)
    </div>
    """, unsafe_allow_html=True)

    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        st.markdown(f'<div class="metric-card"><div class="metric-card-label">Raw Records</div><div class="metric-card-value">{etl_metrics["raw_records"]}</div></div>', unsafe_allow_html=True)
    with m2:
        st.markdown(f'<div class="metric-card"><div class="metric-card-label">Duplicates Dropped</div><div class="metric-card-value">{etl_metrics["duplicates_removed"]}</div></div>', unsafe_allow_html=True)
    with m3:
        st.markdown(f'<div class="metric-card"><div class="metric-card-label">Nulls Handled</div><div class="metric-card-value">{etl_metrics["missing_values_handled"]}</div></div>', unsafe_allow_html=True)
    with m4:
        st.markdown(f'<div class="metric-card"><div class="metric-card-label">Cleaned Records</div><div class="metric-card-value">{etl_metrics["cleaned_records"]}</div></div>', unsafe_allow_html=True)
    with m5:
        st.markdown(f'<div class="metric-card"><div class="metric-card-label">Loaded to DW</div><div class="metric-card-value">{etl_metrics["warehouse_records_loaded"]}</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    st.subheader("1. Raw CSV Dataset (Before Cleaning)")
    raw_csv_path = os.path.join(BASE_DIR, "data", "raw_retail_data.csv")
    if os.path.exists(raw_csv_path):
        raw_df = pd.read_csv(raw_csv_path)
        st.dataframe(raw_df.head(5), use_container_width=True)
        with st.expander("View Full Raw Dataset"):
            st.dataframe(raw_df, use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)

    st.subheader("2. Cleaned Dataset (Post-ETL Transformation)")
    cleaned_csv_path = os.path.join(BASE_DIR, "data", "cleaned_retail_data.csv")
    if os.path.exists(cleaned_csv_path):
        cleaned_df = pd.read_csv(cleaned_csv_path)
        st.dataframe(cleaned_df.head(5), use_container_width=True)
        with st.expander("View Full Cleaned Dataset"):
            st.dataframe(cleaned_df, use_container_width=True)


# ==============================================================================
# 3. DATA WAREHOUSE PAGE
# ==============================================================================
elif "Data Warehouse" in nav_choice:
    st.markdown('<div class="page-title">Data Warehouse & Star Schema</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Dimensional modeling structure separating business event metrics (Fact Table) from descriptive entities (Dimension Tables).</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="info-card">
        <b>Fact Table vs Dimension Tables:</b> Fact tables store measurable business events (e.g. quantities, prices, sales amounts), while dimension tables provide descriptive context (e.g. customer demographics, product categories, store locations, calendar dates) for analytical querying.
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Star Schema Architecture")
    
    col_schema1, col_schema2, col_schema3 = st.columns([1, 1.4, 1])
    with col_schema2:
        st.markdown('<div class="schema-node"><b>DIM_DATE</b><br><span style="font-size:11px; color: var(--text-secondary);">date_id | date | day | month | quarter | year</span></div>', unsafe_allow_html=True)
        st.markdown('<div style="text-align:center; color: var(--text-muted); font-weight:bold;">│</div>', unsafe_allow_html=True)
    
    c_left, c_center, c_right = st.columns([1, 1.4, 1])
    with c_left:
        st.markdown('<div class="schema-node"><b>DIM_CUSTOMER</b><br><span style="font-size:11px; color: var(--text-secondary);">customer_id | customer_name<br>gender | age | city</span></div>', unsafe_allow_html=True)
    with c_center:
        st.markdown('<div class="schema-fact">FACT_SALES<br><span style="font-weight:normal; font-size:12px;">sale_id | date_id | customer_id | product_id | store_id<br>quantity | unit_price | sales_amount</span></div>', unsafe_allow_html=True)
    with c_right:
        st.markdown('<div class="schema-node"><b>DIM_PRODUCT</b><br><span style="font-size:11px; color: var(--text-secondary);">product_id | product_name<br>category | unit_price</span></div>', unsafe_allow_html=True)

    with col_schema2:
        st.markdown('<div style="text-align:center; color: var(--text-muted); font-weight:bold;">│</div>', unsafe_allow_html=True)
        st.markdown('<div class="schema-node"><b>DIM_STORE</b><br><span style="font-size:11px; color: var(--text-secondary);">store_id | store_name | city</span></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.subheader("Data Warehouse Tables Preview")

    t1, t2, t3, t4, t5 = st.tabs(["fact_sales", "dim_customer", "dim_product", "dim_store", "dim_date"])

    with t1:
        st.write("#### Fact Table: `fact_sales`")
        df_fact = run_query("SELECT * FROM fact_sales;")
        st.dataframe(df_fact.head(5), use_container_width=True)
        with st.expander("View Full fact_sales Table"):
            st.dataframe(df_fact, use_container_width=True)

    with t2:
        st.write("#### Dimension Table: `dim_customer`")
        df_cust = run_query("SELECT * FROM dim_customer;")
        st.dataframe(df_cust.head(5), use_container_width=True)
        with st.expander("View Full dim_customer Table"):
            st.dataframe(df_cust, use_container_width=True)

    with t3:
        st.write("#### Dimension Table: `dim_product`")
        df_prod = run_query("SELECT * FROM dim_product;")
        st.dataframe(df_prod.head(5), use_container_width=True)
        with st.expander("View Full dim_product Table"):
            st.dataframe(df_prod, use_container_width=True)

    with t4:
        st.write("#### Dimension Table: `dim_store`")
        df_store = run_query("SELECT * FROM dim_store;")
        st.dataframe(df_store.head(5), use_container_width=True)
        with st.expander("View Full dim_store Table"):
            st.dataframe(df_store, use_container_width=True)

    with t5:
        st.write("#### Dimension Table: `dim_date`")
        df_date = run_query("SELECT * FROM dim_date;")
        st.dataframe(df_date.head(5), use_container_width=True)
        with st.expander("View Full dim_date Table"):
            st.dataframe(df_date, use_container_width=True)


# ==============================================================================
# 4. OLAP ANALYSIS PAGE
# ==============================================================================
elif "OLAP" in nav_choice:
    st.markdown('<div class="page-title">OLAP Analysis Engine</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Interactive demonstration of the 5 core Online Analytical Processing (OLAP) cube operations.</div>', unsafe_allow_html=True)

    olap_tab1, olap_tab2, olap_tab3, olap_tab4, olap_tab5 = st.tabs([
        "1. Roll-up", "2. Drill-down", "3. Slice", "4. Dice", "5. Pivot"
    ])

    # 1. ROLL-UP
    with olap_tab1:
        st.markdown('<div class="flow-banner">DAY &nbsp;&nbsp;➔&nbsp;&nbsp; MONTH &nbsp;&nbsp;➔&nbsp;&nbsp; QUARTER &nbsp;&nbsp;➔&nbsp;&nbsp; YEAR</div>', unsafe_allow_html=True)
        st.caption("Roll-up aggregates sales metrics by climbing up a concept hierarchy (from detailed daily items to higher time abstractions).")

        level = st.radio("Select Aggregation Hierarchy Level:", ["Yearly", "Quarterly", "Monthly", "Daily"], horizontal=True)

        if level == "Yearly":
            df_rollup = run_query("SELECT d.year, SUM(f.sales_amount) as total_sales FROM fact_sales f JOIN dim_date d ON f.date_id = d.date_id GROUP BY d.year;")
            x_col = 'year'
        elif level == "Quarterly":
            df_rollup = run_query("SELECT 'Q' || d.quarter || ' ' || d.year as quarter_year, SUM(f.sales_amount) as total_sales FROM fact_sales f JOIN dim_date d ON f.date_id = d.date_id GROUP BY d.year, d.quarter;")
            x_col = 'quarter_year'
        elif level == "Monthly":
            df_rollup = run_query("SELECT d.month, d.year, SUM(f.sales_amount) as total_sales FROM fact_sales f JOIN dim_date d ON f.date_id = d.date_id GROUP BY d.year, d.month;")
            df_rollup['month_name'] = df_rollup['month'].apply(lambda m: pd.to_datetime(m, format='%m').strftime('%B'))
            x_col = 'month_name'
        else:
            df_rollup = run_query("SELECT d.date, SUM(f.sales_amount) as total_sales FROM fact_sales f JOIN dim_date d ON f.date_id = d.date_id GROUP BY d.date ORDER BY d.date;")
            x_col = 'date'

        fig_ru = px.bar(df_rollup, x=x_col, y='total_sales', labels={'total_sales': 'Total Sales (₹)'}, color_discrete_sequence=['#C96A3D'])
        apply_chart_theme(fig_ru, height=300)
        st.plotly_chart(fig_ru, use_container_width=True)
        st.dataframe(df_rollup, use_container_width=True)

    # 2. DRILL-DOWN
    with olap_tab2:
        st.markdown('<div class="flow-banner">YEAR &nbsp;&nbsp;➔&nbsp;&nbsp; QUARTER &nbsp;&nbsp;➔&nbsp;&nbsp; MONTH &nbsp;&nbsp;➔&nbsp;&nbsp; DAY</div>', unsafe_allow_html=True)
        st.caption("Drill-down navigates from higher-level summary data to lower-level detailed transactions down the concept hierarchy.")

        c_d1, c_d2, c_d3 = st.columns(3)
        with c_d1:
            selected_year = st.selectbox("Step 1: Select Year", [2026])
        with c_d2:
            df_q = run_query(f"SELECT DISTINCT d.quarter FROM fact_sales f JOIN dim_date d ON f.date_id = d.date_id WHERE d.year = {selected_year};")
            quarters = df_q['quarter'].tolist() if not df_q.empty else [1]
            selected_q = st.selectbox("Step 2: Select Quarter", quarters)
        with c_d3:
            df_m = run_query(f"SELECT DISTINCT d.month FROM fact_sales f JOIN dim_date d ON f.date_id = d.date_id WHERE d.year = {selected_year} AND d.quarter = {selected_q};")
            months = df_m['month'].tolist() if not df_m.empty else [1]
            selected_m = st.selectbox("Step 3: Select Month", months)

        df_drill = run_query(f"""
            SELECT d.date, p.product_name, c.customer_name, f.quantity, f.sales_amount 
            FROM fact_sales f 
            JOIN dim_date d ON f.date_id = d.date_id 
            JOIN dim_product p ON f.product_id = p.product_id
            JOIN dim_customer c ON f.customer_id = c.customer_id
            WHERE d.year = {selected_year} AND d.quarter = {selected_q} AND d.month = {selected_m};
        """)
        st.write(f"#### Detailed Daily Transactions for Year {selected_year}, Q{selected_q}, Month {selected_m}")
        st.dataframe(df_drill, use_container_width=True)

    # 3. SLICE
    with olap_tab3:
        st.markdown('<div class="flow-banner">ALL DATA &nbsp;&nbsp;➔&nbsp;&nbsp; ONE DIMENSION FILTER &nbsp;&nbsp;➔&nbsp;&nbsp; SUB-CUBE</div>', unsafe_allow_html=True)
        st.caption("Slice performs a selection on a single dimension of the data cube, returning a sub-cube slice.")

        categories = run_query("SELECT DISTINCT category FROM dim_product;")['category'].tolist()
        slice_cat = st.selectbox("Select Dimension Filter (Product Category):", categories)

        df_slice = run_query("""
            SELECT f.sale_id, d.date, c.customer_name, p.product_name, p.category, f.sales_amount
            FROM fact_sales f
            JOIN dim_date d ON f.date_id = d.date_id
            JOIN dim_customer c ON f.customer_id = c.customer_id
            JOIN dim_product p ON f.product_id = p.product_id
            WHERE p.category = ?;
        """, (slice_cat,))
        
        st.write(f"#### Sliced Dataset for Category = `{slice_cat}` ({len(df_slice)} records)")
        st.dataframe(df_slice, use_container_width=True)

    # 4. DICE
    with olap_tab4:
        st.markdown('<div class="flow-banner">YEAR + CATEGORY + CITY &nbsp;&nbsp;➔&nbsp;&nbsp; SUB-CUBE</div>', unsafe_allow_html=True)
        st.caption("Dice defines a sub-cube by performing a selection across two or more dimensions simultaneously.")

        d_col1, d_col2, d_col3 = st.columns(3)
        with d_col1:
            sel_year = st.selectbox("Filter 1: Year", [2026])
        with d_col2:
            cats = run_query("SELECT DISTINCT category FROM dim_product;")['category'].tolist()
            sel_cat = st.selectbox("Filter 2: Category", cats)
        with d_col3:
            cities = run_query("SELECT DISTINCT city FROM dim_customer;")['city'].tolist()
            sel_city = st.selectbox("Filter 3: City", cities)

        df_dice = run_query("""
            SELECT f.sale_id, d.date, d.year, c.customer_name, c.city, p.product_name, p.category, f.sales_amount
            FROM fact_sales f
            JOIN dim_date d ON f.date_id = d.date_id
            JOIN dim_customer c ON f.customer_id = c.customer_id
            JOIN dim_product p ON f.product_id = p.product_id
            WHERE d.year = ? AND p.category = ? AND c.city = ?;
        """, (sel_year, sel_cat, sel_city))

        st.write(f"#### Diced Sub-cube ({len(df_dice)} matching records)")
        st.dataframe(df_dice, use_container_width=True)

    # 5. PIVOT
    with olap_tab5:
        st.markdown('<div class="flow-banner">Rows = City &nbsp;&nbsp;|&nbsp;&nbsp; Columns = Product Category &nbsp;&nbsp;|&nbsp;&nbsp; Values = Total Sales (₹)</div>', unsafe_allow_html=True)
        st.caption("Pivot rotates the data axes to present a cross-tabulation matrix of the data cube.")

        pivot_df = run_query("""
            SELECT c.city, p.category, SUM(f.sales_amount) as total_sales
            FROM fact_sales f
            JOIN dim_customer c ON f.customer_id = c.customer_id
            JOIN dim_product p ON f.product_id = p.product_id
            GROUP BY c.city, p.category;
        """)
        
        cross_tab = pivot_df.pivot(index='city', columns='category', values='total_sales').fillna(0)
        st.write("#### Cross-Tabulation Matrix")
        st.dataframe(cross_tab, use_container_width=True)

        fig_pivot = px.imshow(cross_tab, text_auto=True, color_continuous_scale="Oranges", labels=dict(x="Category", y="City", color="Sales (₹)"))
        apply_chart_theme(fig_pivot, height=300)
        st.plotly_chart(fig_pivot, use_container_width=True)


# ==============================================================================
# 5. DATA MINING PAGE
# ==============================================================================
elif "Data Mining" in nav_choice:
    st.markdown('<div class="page-title">Data Mining Module</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Machine learning algorithms for customer classification, basket association analysis, and customer clustering.</div>', unsafe_allow_html=True)

    dm_tab1, dm_tab2, dm_tab3 = st.tabs([
        "A. Decision Tree Classification",
        "B. Apriori Association Rules",
        "C. K-Means Customer Clustering"
    ])

    # A. DECISION TREE
    with dm_tab1:
        st.markdown("""
        <div class="dm-info-box">
            <b>WHAT?</b> Predict whether a customer is <i>High Value</i> or <i>Regular</i>.<br>
            <b>INPUT FEATURES:</b> Total Spending, Purchase Frequency, Average Order Value, Age<br>
            <b>MODEL:</b> Decision Tree Classifier (max_depth=3)<br>
            <b>TARGET:</b> Is_High_Value (Binary 1/0 based on median spend threshold)
        </div>
        """, unsafe_allow_html=True)

        dt_res = train_decision_tree()
        if dt_res is not None:
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown(f'<div class="metric-card"><div class="metric-card-label">Dataset Size</div><div class="metric-card-value">{len(dt_res["df"])} Customers</div></div>', unsafe_allow_html=True)
            with c2:
                st.markdown(f'<div class="metric-card"><div class="metric-card-label">Train / Test Split</div><div class="metric-card-value">{dt_res["X_train_len"]} / {dt_res["X_test_len"]}</div></div>', unsafe_allow_html=True)
            with c3:
                st.markdown(f'<div class="metric-card"><div class="metric-card-label">Model Accuracy</div><div class="metric-card-value">{dt_res["accuracy"] * 100:.1f}%</div></div>', unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            st.subheader("Confusion Matrix")
            cm_df = pd.DataFrame(dt_res["confusion_matrix"], index=['Actual Regular', 'Actual High Value'], columns=['Pred Regular', 'Pred High Value'])
            st.table(cm_df)

            with st.expander("View Training Data"):
                st.dataframe(dt_res["df"][['customer_name', 'age', 'purchase_frequency', 'total_spending', 'avg_order_value', 'customer_type']], use_container_width=True)

            st.markdown("<br>", unsafe_allow_html=True)
            st.subheader("🔮 Live Customer Value Classifier")
            p_col1, p_col2, p_col3, p_col4 = st.columns(4)
            with p_col1:
                in_spend = st.number_input("Total Spending (₹)", min_value=0.0, value=35000.0, step=1000.0)
            with p_col2:
                in_freq = st.number_input("Purchase Frequency", min_value=1, value=5, step=1)
            with p_col3:
                in_aov = st.number_input("Avg Order Value (₹)", min_value=0.0, value=7000.0, step=500.0)
            with p_col4:
                in_age = st.number_input("Customer Age", min_value=18, value=32, step=1)

            if st.button("Classify Customer"):
                pred_label = predict_customer_value(dt_res["model"], in_spend, in_freq, in_aov, in_age)
                if pred_label == "High Value":
                    st.success(f"Classified Result: **{pred_label} Customer** (Customer spending & frequency exceed baseline thresholds)")
                else:
                    st.info(f"Classified Result: **{pred_label} Customer**")

    # B. APRIORI
    with dm_tab2:
        st.markdown("""
        <div class="dm-info-box">
            <b>WHAT?</b> Finds products that are frequently purchased together (Market Basket Analysis).<br>
            <b>METRICS:</b> Support (Frequency), Confidence (Conditional Probability), Lift (Association Strength)
        </div>
        """, unsafe_allow_html=True)

        sp_col1, sp_col2 = st.columns(2)
        with sp_col1:
            min_sup = st.slider("Minimum Support Threshold", min_value=0.02, max_value=0.30, value=0.08, step=0.01)
        with sp_col2:
            min_conf = st.slider("Minimum Confidence Threshold", min_value=0.20, max_value=1.00, value=0.50, step=0.05)

        apr_res = run_apriori(min_support=min_sup, min_confidence=min_conf)

        if "error" in apr_res:
            st.warning(apr_res["error"])
        else:
            st.markdown("<br>", unsafe_allow_html=True)
            top_r = apr_res['rules'].sort_values(by=['confidence', 'lift'], ascending=False).iloc[0]
            
            st.markdown(f'''
            <div class="metric-card">
                <div class="metric-card-label">🏆 STRONGEST GENERATED ASSOCIATION RULE</div>
                <div style="font-size: 18px; font-weight: 800; color: var(--text-primary); margin-top: 4px;">{top_r['antecedents_str']} ➔ {top_r['consequents_str']}</div>
                <div style="font-size: 13px; color: var(--accent-primary); font-weight: 600; margin-top: 4px;">Confidence: {top_r['confidence']*100:.0f}% | Lift: {top_r['lift']} | Support: {top_r['support']}</div>
            </div>
            ''', unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            st.subheader("Generated Association Rules Table")
            rules_display = apr_res['rules'][['antecedents_str', 'consequents_str', 'support', 'confidence', 'lift']].rename(
                columns={'antecedents_str': 'Antecedent (If Purchased)', 'consequents_str': 'Consequent (Then Also Purchased)',
                         'support': 'Support', 'confidence': 'Confidence', 'lift': 'Lift'}
            )
            st.dataframe(rules_display, use_container_width=True)

            with st.expander("View Rule Interpretations"):
                for _, r in apr_res['rules'].iterrows():
                    st.info(f"👉 **Rule:** If customer buys **[{r['antecedents_str']}]**, they are likely to also buy **[{r['consequents_str']}]** (Confidence: {r['confidence']*100:.0f}%, Lift: {r['lift']})")

    # C. K-MEANS
    with dm_tab3:
        st.markdown("""
        <div class="dm-info-box">
            <b>WHAT?</b> Groups customers with similar purchasing behaviour into <i>K=3</i> clusters.<br>
            <b>FEATURES:</b> Total Spending, Purchase Frequency, Average Order Value
        </div>
        """, unsafe_allow_html=True)

        km_res = run_kmeans_clustering(n_clusters=3)
        if "error" in km_res:
            st.warning(km_res["error"])
        else:
            cluster_df = km_res["df"]
            
            fig_km = px.scatter(cluster_df, x='total_spending', y='purchase_frequency', color='cluster_label',
                                hover_data=['customer_name', 'city', 'avg_order_value'],
                                labels={'total_spending': 'Total Spending (₹)', 'purchase_frequency': 'Purchase Frequency'},
                                size='avg_order_value', color_discrete_sequence=['#C96A3D', '#D99A3D', '#7C3A1D'])
            apply_chart_theme(fig_km, height=320)
            st.plotly_chart(fig_km, use_container_width=True)

            with st.expander("View Customer Cluster Assignments"):
                st.dataframe(cluster_df[['customer_id', 'customer_name', 'city', 'total_spending', 'purchase_frequency', 'avg_order_value', 'cluster_label']], use_container_width=True)

            st.caption("Note: Cluster labels (High Value, Frequent/Medium Value, Low Value) are descriptive interpretations of the cluster centers.")


# ==============================================================================
# 6. ABOUT PROJECT PAGE
# ==============================================================================
elif "About" in nav_choice:
    st.markdown('<div class="page-title">About Mini-Project & Viva Guide</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Comprehensive summary of architecture, technology stack, DWDM concept mapping, and viva examination guide.</div>', unsafe_allow_html=True)

    st.subheader("PROJECT OVERVIEW")
    st.markdown("""
    This **Retail Sales, Data Warehouse & Customer Behaviour Mining System** is an educational mini-project developed for BTech CSE Data Warehousing and Data Mining (DWDM) coursework. It demonstrates an end-to-end data processing workflow from raw retail CSV data ingestion to Star Schema dimensional modeling, OLAP operations, and machine learning algorithm execution.
    """)

    st.markdown("<br>", unsafe_allow_html=True)
    st.subheader("PROJECT WORKFLOW")
    st.markdown("""
    <div class="flow-banner">
        Raw Data CSV &nbsp;➔&nbsp; ETL Cleaning &nbsp;➔&nbsp; SQLite Star Schema &nbsp;➔&nbsp; OLAP Operations &nbsp;➔&nbsp; Data Mining &nbsp;➔&nbsp; Business Insights
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.subheader("TECHNOLOGY STACK")
    st.markdown("""
    - **Python**: Core programming language
    - **Streamlit**: Web dashboard UI framework
    - **SQLite**: Local relational Data Warehouse engine
    - **Pandas**: Data manipulation & ETL processing
    - **Plotly**: Dynamic data visualizations & charts
    - **Scikit-learn**: Decision Tree classification & K-Means clustering
    - **MLxtend**: Apriori association rule mining
    """)

    st.markdown("<br>", unsafe_allow_html=True)
    st.subheader("DWDM CONCEPTS MAPPING")
    st.markdown("""
    | DWDM Concept | Implementation Detail |
    | :--- | :--- |
    | **ETL Pipeline** | Cleaned missing/duplicate values from CSV and populated SQLite Star Schema |
    | **Star Schema** | `fact_sales` surrounded by `dim_date`, `dim_customer`, `dim_product`, `dim_store` |
    | **OLAP Operations** | Roll-up, Drill-down, Slice, Dice, and Pivot implemented interactively |
    | **Classification** | Decision Tree classifier predicting High Value vs Regular customers |
    | **Association Mining**| Apriori algorithm discovering co-purchase rules (Support, Confidence, Lift) |
    | **Clustering** | K-Means partitioning customers into 3 behavioral segments |
    """)

    st.markdown("<br>", unsafe_allow_html=True)
    st.subheader("VIVA QUICK REFERENCE")

    with st.expander("Q1. What is the difference between a Fact table and a Dimension table?"):
        st.write("""
        *Answer:* A **Fact table** contains numerical metrics/measurements of business events (e.g. quantity, unit price, total sales amount), whereas **Dimension tables** contain descriptive context (e.g. customer name, product category, store location, date) used to slice and dice the facts.
        """)

    with st.expander("Q2. What is the difference between Roll-up and Drill-down?"):
        st.write("""
        *Answer:*  
        - **Roll-up** performs aggregation by climbing up a concept hierarchy (e.g. Day ➔ Month ➔ Year), decreasing detail.  
        - **Drill-down** moves down the hierarchy (e.g. Year ➔ Month ➔ Day), increasing detail.
        """)

    with st.expander("Q3. What are Support, Confidence, and Lift in Apriori?"):
        st.write("""
        *Answer:*  
        - **Support:** Proportion of transactions containing itemset $X$.  
        - **Confidence:** Probability of purchasing $Y$ given $X$ has been purchased: $P(Y|X)$.  
        - **Lift:** Ratio of observed support to expected support if $X$ and $Y$ were independent ($Lift > 1$ indicates positive association).
        """)


# Subtle Academic Footer
st.markdown("""
<div class="app-footer">
    Retail Sales, Data Warehouse & Customer Behaviour Mining System &nbsp;•&nbsp; BTech CSE DWDM Mini Project<br>
    Python &nbsp;|&nbsp; Streamlit &nbsp;|&nbsp; SQLite &nbsp;|&nbsp; Pandas &nbsp;|&nbsp; Plotly &nbsp;|&nbsp; Scikit-Learn &nbsp;|&nbsp; MLxtend
</div>
""", unsafe_allow_html=True)
