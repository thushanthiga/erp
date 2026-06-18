# app.py
import streamlit as st
import pandas as pd
import numpy as np
import mysql.connector
from mysql.connector import Error
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="SME ERP Data Mining Platform",
    page_icon="📊",
    layout="wide"
)

# Database connection
def get_db_connection():
    try:
        connection = mysql.connector.connect(
            host='localhost',
            database='sme_erp_analytics',
            user='root',
            password='Root1234@'
        )
        return connection
    except Error as e:
        st.error(f"Database connection error: {e}")
        return None

# Plotly styling helper
def style_plotly_fig(fig):
    fig.update_layout(
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(family="Outfit, sans-serif", color="#64748b"),
        margin=dict(l=40, r=40, t=50, b=40),
        xaxis=dict(
            gridcolor="rgba(148, 163, 184, 0.1)",
            linecolor="rgba(148, 163, 184, 0.2)",
            tickfont=dict(color="#64748b")
        ),
        yaxis=dict(
            gridcolor="rgba(148, 163, 184, 0.1)",
            linecolor="rgba(148, 163, 184, 0.2)",
            tickfont=dict(color="#64748b")
        )
    )
    return fig

# Initialize database tables
def init_database():
    conn = get_db_connection()
    if conn:
        cursor = conn.cursor()
        
        # Self-healing database check: Seed only if the raw table doesn't have the expected 1930 records
        need_seeding = False
        try:
            cursor.execute("SELECT COUNT(*) FROM raw_erp_data")
            count = cursor.fetchone()[0]
            if count != 1930:
                need_seeding = True
        except Error:
            need_seeding = True
            
        if need_seeding:
            try:
                # Drop existing tables to ensure clean matching schemas
                cursor.execute("DROP TABLE IF EXISTS raw_erp_data")
                cursor.execute("DROP TABLE IF EXISTS processed_erp_data")
                cursor.execute("DROP TABLE IF EXISTS anomaly_detection")
                cursor.execute("DROP TABLE IF EXISTS forecasting_results")
                cursor.execute("DROP TABLE IF EXISTS analytics_table")
                
                # Recreate tables
                cursor.execute("""
                CREATE TABLE raw_erp_data (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    transaction_id VARCHAR(50),
                    customer_id VARCHAR(50),
                    product_id VARCHAR(50),
                    product_name VARCHAR(200),
                    category VARCHAR(100),
                    quantity INT,
                    unit_price DECIMAL(10,2),
                    transaction_date DATE,
                    payment_method VARCHAR(50),
                    status VARCHAR(50),
                    region VARCHAR(100),
                    sales_rep VARCHAR(100)
                )""")
                
                cursor.execute("""
                CREATE TABLE processed_erp_data (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    transaction_id VARCHAR(50),
                    customer_id VARCHAR(50),
                    product_id VARCHAR(50),
                    product_name VARCHAR(200),
                    category VARCHAR(100),
                    quantity INT,
                    unit_price DECIMAL(10,2),
                    total_amount DECIMAL(12,2),
                    transaction_date DATE,
                    payment_method VARCHAR(50),
                    status VARCHAR(50),
                    region VARCHAR(100),
                    sales_rep VARCHAR(100),
                    processed_date DATE,
                    is_anomaly BOOLEAN DEFAULT FALSE,
                    anomaly_score FLOAT DEFAULT 0.0
                )""")
                
                cursor.execute("""
                CREATE TABLE anomaly_detection (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    transaction_id VARCHAR(50),
                    anomaly_type VARCHAR(100),
                    anomaly_score FLOAT,
                    detected_date DATE,
                    explanation TEXT,
                    severity VARCHAR(20),
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )""")
                
                cursor.execute("""
                CREATE TABLE forecasting_results (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    forecast_date DATE,
                    predicted_sales DECIMAL(12,2),
                    lower_bound DECIMAL(12,2),
                    upper_bound DECIMAL(12,2),
                    confidence_level FLOAT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )""")
                
                cursor.execute("""
                CREATE TABLE analytics_table (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    analysis_type VARCHAR(100),
                    analysis_date DATE,
                    metric_name VARCHAR(200),
                    metric_value DECIMAL(12,2),
                    category VARCHAR(100),
                    recommendations TEXT,
                    confidence_score FLOAT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )""")
                
                # Load CSV datasets
                archive_dir = "/Users/daakka/Downloads/erp/archive"
                orders_df = pd.read_csv(open(f"{archive_dir}/SalesOrders.csv", encoding="utf-8-sig", errors="replace"))
                items_df = pd.read_csv(open(f"{archive_dir}/SalesOrderItems.csv", encoding="utf-8-sig", errors="replace"))
                products_df = pd.read_csv(open(f"{archive_dir}/Products.csv", encoding="utf-8-sig", errors="replace"))
                product_texts_df = pd.read_csv(open(f"{archive_dir}/ProductTexts.csv", encoding="utf-8-sig", errors="replace"))
                categories_df = pd.read_csv(open(f"{archive_dir}/ProductCategoryText.csv", encoding="utf-8-sig", errors="replace"))
                partners_df = pd.read_csv(open(f"{archive_dir}/BusinessPartners.csv", encoding="utf-8-sig", errors="replace"))
                addresses_df = pd.read_csv(open(f"{archive_dir}/Addresses.csv", encoding="utf-8-sig", errors="replace"))
                employees_df = pd.read_csv(open(f"{archive_dir}/Employees.csv", encoding="latin1"))
                
                # 1. Process orders
                orders_subset = orders_df[['SALESORDERID', 'PARTNERID', 'CREATEDAT', 'CREATEDBY', 'LIFECYCLESTATUS']].rename(
                    columns={'CREATEDAT': 'ORDER_DATE', 'CREATEDBY': 'EMPLOYEEID', 'LIFECYCLESTATUS': 'ORDER_STATUS'}
                )
                
                # 2. Process products and category text
                pt_en = product_texts_df[product_texts_df['LANGUAGE'] == 'EN'][['PRODUCTID', 'SHORT_DESCR']].rename(
                    columns={'SHORT_DESCR': 'PRODUCT_NAME'}
                )
                cat_en = categories_df[categories_df['LANGUAGE'] == 'EN'][['PRODCATEGORYID', 'SHORT_DESCR']].rename(
                    columns={'SHORT_DESCR': 'CATEGORY_NAME'}
                )
                products_subset = products_df[['PRODUCTID', 'PRODCATEGORYID', 'PRICE']]
                products_enriched = pd.merge(products_subset, pt_en, on='PRODUCTID', how='left')
                products_enriched = pd.merge(products_enriched, cat_en, on='PRODCATEGORYID', how='left')
                
                # 3. Process partners and address for region
                partners_subset = partners_df[['PARTNERID', 'ADDRESSID']]
                addresses_subset = addresses_df[['ADDRESSID', 'REGION', 'COUNTRY']]
                partners_enriched = pd.merge(partners_subset, addresses_subset, on='ADDRESSID', how='left')
                
                # 4. Process employees for sales rep name
                employees_subset = employees_df[['EMPLOYEEID', 'NAME_FIRST', 'NAME_LAST']].copy()
                employees_subset['SALES_REP'] = employees_subset['NAME_FIRST'].fillna('') + ' ' + employees_subset['NAME_LAST'].fillna('')
                
                # 5. Merge all into items
                df = items_df[['SALESORDERID', 'PRODUCTID', 'QUANTITY', 'NETAMOUNT']].copy()
                df = pd.merge(df, orders_subset, on='SALESORDERID', how='left')
                df = pd.merge(df, products_enriched, on='PRODUCTID', how='left')
                df = pd.merge(df, partners_enriched, on='PARTNERID', how='left')
                df = pd.merge(df, employees_subset[['EMPLOYEEID', 'SALES_REP']], on='EMPLOYEEID', how='left')
                
                insert_query = """
                INSERT INTO raw_erp_data 
                (transaction_id, customer_id, product_id, product_name, category,
                 quantity, unit_price, transaction_date, payment_method, status, region, sales_rep)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """
                
                payment_methods = ["Bank Transfer", "Credit Card", "Cash"]
                insert_data = []
                for _, row in df.iterrows():
                    date_str = str(row['ORDER_DATE']).split('.')[0]
                    if len(date_str) >= 8:
                        txn_date = f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]}"
                    else:
                        txn_date = "2018-01-01"
                        
                    qty = int(row['QUANTITY']) if pd.notna(row['QUANTITY']) else 1
                    net_amount = float(row['NETAMOUNT']) if pd.notna(row['NETAMOUNT']) else 0.0
                    unit_price = net_amount / qty if qty > 0 else float(row['PRICE']) if pd.notna(row['PRICE']) else 0.0
                    
                    try:
                        order_id_val = int(row['SALESORDERID'])
                    except (ValueError, TypeError):
                        order_id_val = 0
                    pay_method = payment_methods[order_id_val % 3]
                    
                    insert_data.append((
                        str(row['SALESORDERID']),
                        str(row['PARTNERID']),
                        str(row['PRODUCTID']),
                        str(row['PRODUCT_NAME']) if pd.notna(row['PRODUCT_NAME']) else "Unknown Product",
                        str(row['CATEGORY_NAME']) if pd.notna(row['CATEGORY_NAME']) else "Unknown Category",
                        qty,
                        unit_price,
                        txn_date,
                        pay_method,
                        str(row['ORDER_STATUS']) if pd.notna(row['ORDER_STATUS']) else "N",
                        str(row['REGION']) if pd.notna(row['REGION']) else "Global",
                        str(row['SALES_REP']) if pd.notna(row['SALES_REP']) else "Unknown Rep"
                    ))
                
                cursor.executemany(insert_query, insert_data)
                conn.commit()
                st.info(f"📦 Database initialized. Seeded {len(df)} transactions from CSV archive datasets.")
            except Exception as e:
                st.error(f"Error loading archive data: {e}")
        
        cursor.close()
        conn.close()

# Function to load raw data
def load_raw_data():
    conn = get_db_connection()
    if conn:
        query = "SELECT * FROM raw_erp_data ORDER BY transaction_date DESC"
        df = pd.read_sql(query, conn)
        conn.close()
        return df
    return pd.DataFrame()

# Function to load processed data
def load_processed_data():
    conn = get_db_connection()
    if conn:
        query = "SELECT * FROM processed_erp_data ORDER BY transaction_date DESC"
        df = pd.read_sql(query, conn)
        conn.close()
        return df
    return pd.DataFrame()

# ETL Pipeline
def run_etl_pipeline():
    st.subheader("🔄 ETL Pipeline Execution")
    
    raw_df = load_raw_data()
    
    if raw_df.empty:
        st.warning("No raw data found!")
        return
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    # Extract phase
    status_text.text("Extracting data from source...")
    progress_bar.progress(25)
    
    # Transform phase
    status_text.text("Transforming data...")
    processed_df = raw_df.copy()
    
    # Data cleaning
    processed_df['total_amount'] = processed_df['quantity'] * processed_df['unit_price']
    processed_df['processed_date'] = datetime.now().date()
    processed_df['is_anomaly'] = False
    processed_df['anomaly_score'] = 0.0
    
    # Handle missing values
    processed_df.fillna({'region': 'Unknown', 'sales_rep': 'Unassigned'}, inplace=True)
    
    progress_bar.progress(75)
    
    # Load phase
    status_text.text("Loading transformed data to processed table...")
    
    conn = get_db_connection()
    if conn:
        cursor = conn.cursor()
        
        # Clear existing processed data
        cursor.execute("TRUNCATE TABLE processed_erp_data")
        
        # Insert transformed data in batch
        insert_query = """
        INSERT INTO processed_erp_data 
        (transaction_id, customer_id, product_id, product_name, category, quantity, 
         unit_price, total_amount, transaction_date, payment_method, status, region, 
         sales_rep, processed_date, is_anomaly, anomaly_score)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """
        insert_data = [
            (
                row['transaction_id'], row['customer_id'], row['product_id'], 
                row['product_name'], row['category'], int(row['quantity']), float(row['unit_price']),
                float(row['total_amount']), str(row['transaction_date']), row['payment_method'],
                row['status'], row['region'], row['sales_rep'], str(row['processed_date']),
                bool(row['is_anomaly']), float(row['anomaly_score'])
            )
            for _, row in processed_df.iterrows()
        ]
        cursor.executemany(insert_query, insert_data)
        
        conn.commit()
        cursor.close()
        conn.close()
        
        progress_bar.progress(100)
        status_text.text("ETL Pipeline completed successfully!")
        st.success("✅ Data has been successfully processed and loaded!")
        
        # Run anomaly detection after ETL
        detect_anomalies()

# Anomaly Detection
def detect_anomalies():
    st.subheader("🔍 Anomaly Detection")
    
    df = load_processed_data()
    
    if df.empty:
        st.warning("No processed data available!")
        return
    
    # Prepare features for anomaly detection
    features = df[['quantity', 'unit_price', 'total_amount']].copy()
    features = features.fillna(features.mean())
    
    # Scale features
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)
    
    # Apply Isolation Forest
    iso_forest = IsolationForest(contamination=0.1, random_state=42)
    predictions = iso_forest.fit_predict(features_scaled)
    anomaly_scores = iso_forest.score_samples(features_scaled)
    
    # Update anomalies in database
    conn = get_db_connection()
    if conn:
        cursor = conn.cursor()
        
        # Truncate anomaly detection table first to avoid duplicate entries on re-run
        cursor.execute("TRUNCATE TABLE anomaly_detection")
        
        update_query = """
        UPDATE processed_erp_data 
        SET is_anomaly = %s, anomaly_score = %s 
        WHERE id = %s
        """
        update_data = []
        anomaly_inserts = []
        anomaly_query = """
        INSERT INTO anomaly_detection 
        (transaction_id, anomaly_type, anomaly_score, detected_date, explanation, severity)
        VALUES (%s, %s, %s, %s, %s, %s)
        """
        
        for idx, (pred, score) in enumerate(zip(predictions, anomaly_scores)):
            is_anomaly = bool(pred == -1)
            normalized_score = float((score - anomaly_scores.min()) / (anomaly_scores.max() - anomaly_scores.min()))
            
            update_data.append((is_anomaly, normalized_score, int(df.iloc[idx]['id'])))
            
            if is_anomaly:
                explanation = "Transaction shows unusual pattern in quantity/price/sales"
                severity = "High" if normalized_score > 0.8 else "Medium"
                anomaly_inserts.append((
                    str(df.iloc[idx]['transaction_id']), 
                    "Transaction Anomaly", 
                    normalized_score,
                    str(datetime.now().date()),
                    explanation,
                    severity
                ))
                
        cursor.executemany(update_query, update_data)
        if anomaly_inserts:
            cursor.executemany(anomaly_query, anomaly_inserts)
            
        conn.commit()
        cursor.close()
        conn.close()
        
        st.success(f"✅ Anomaly detection completed! Found {sum(predictions == -1)} anomalies.")
        
        # Display anomalies
        anomalies_df = df[predictions == -1]
        if not anomalies_df.empty:
            st.subheader("Detected Anomalies")
            st.dataframe(anomalies_df[['transaction_id', 'customer_id', 'total_amount', 'quantity']])
    
    return df

# Sales Forecasting
def forecast_sales():
    st.subheader("📈 Sales Forecasting")
    
    df = load_processed_data()
    
    if df.empty:
        st.warning("No data available for forecasting!")
        return
    
    # Prepare time series data
    df['transaction_date'] = pd.to_datetime(df['transaction_date'])
    daily_sales = df.groupby('transaction_date')['total_amount'].sum().reset_index()
    daily_sales = daily_sales.set_index('transaction_date')
    
    # Fill missing dates
    date_range = pd.date_range(start=daily_sales.index.min(), end=daily_sales.index.max(), freq='D')
    daily_sales = daily_sales.reindex(date_range, fill_value=0)
    
    # Simple forecasting using moving average
    if len(daily_sales) > 7:
        # Calculate moving average
        daily_sales['MA_7'] = daily_sales['total_amount'].rolling(window=7).mean()
        
        # Forecast next 30 days
        last_30_days = daily_sales['total_amount'].iloc[-30:].mean()
        future_dates = pd.date_range(start=daily_sales.index[-1] + timedelta(days=1), periods=30, freq='D')
        forecast_values = [last_30_days + np.random.normal(0, last_30_days * 0.1) for _ in range(30)]
        
        # Create forecast dataframe
        forecast_df = pd.DataFrame({
            'date': future_dates,
            'predicted_sales': forecast_values,
            'lower_bound': [v * 0.8 for v in forecast_values],
            'upper_bound': [v * 1.2 for v in forecast_values]
        })
        
        # Store forecasts in database
        conn = get_db_connection()
        if conn:
            cursor = conn.cursor()
            # Clear previous forecast results to prevent duplicate stacking
            cursor.execute("TRUNCATE TABLE forecasting_results")
            
            insert_query = """
            INSERT INTO forecasting_results 
            (forecast_date, predicted_sales, lower_bound, upper_bound, confidence_level)
            VALUES (%s, %s, %s, %s, %s)
            """
            insert_data = [
                (str(row['date'].date()), float(row['predicted_sales']), 
                 float(row['lower_bound']), float(row['upper_bound']), 0.80)
                for _, row in forecast_df.iterrows()
            ]
            cursor.executemany(insert_query, insert_data)
            conn.commit()
            cursor.close()
            conn.close()
        
        # Plot
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=daily_sales.index, y=daily_sales['total_amount'], 
                                  mode='lines', name='Historical Sales', line=dict(color='#3b82f6', width=2)))
        fig.add_trace(go.Scatter(x=forecast_df['date'], y=forecast_df['predicted_sales'], 
                                  mode='lines', name='Forecast', line=dict(color='#8b5cf6', dash='dash', width=2)))
        fig.add_trace(go.Scatter(x=forecast_df['date'], y=forecast_df['upper_bound'], 
                                  mode='lines', name='Upper Bound', line=dict(color='#94a3b8', dash='dot', width=1)))
        fig.add_trace(go.Scatter(x=forecast_df['date'], y=forecast_df['lower_bound'], 
                                  mode='lines', name='Lower Bound', line=dict(color='#94a3b8', dash='dot', width=1)))
        
        fig.update_layout(title="Sales Forecast - Next 30 Days", 
                          xaxis_title="Date", 
                          yaxis_title="Sales Amount (₹)")
        fig = style_plotly_fig(fig)
        st.plotly_chart(fig, use_container_width=True)
        
        st.info(f"📊 Predicted average daily sales for next 30 days: ₹{last_30_days:,.2f}")
    else:
        st.warning("Insufficient data for forecasting. Need at least 7 days of data.")

# Usage Analytics
def usage_analytics():
    st.subheader("📊 Usage Analytics")
    
    df = load_processed_data()
    
    if df.empty:
        st.warning("No data available!")
        return
    
    total_sales = df['total_amount'].sum()
    total_transactions = len(df)
    avg_transaction = df['total_amount'].mean()
    unique_customers = df['customer_id'].nunique()
    
    # Custom HTML KPI Cards
    st.markdown(
        f"""
        <div style="display: flex; gap: 1rem; margin-bottom: 2rem; flex-wrap: wrap;">
            <div class="kpi-card" style="flex: 1; min-width: 220px;">
                <div class="kpi-title">Total Sales</div>
                <div class="kpi-value" style="color: #2563eb;">₹{total_sales:,.2f}</div>
            </div>
            <div class="kpi-card" style="flex: 1; min-width: 220px;">
                <div class="kpi-title">Total Transactions</div>
                <div class="kpi-value" style="color: #0d9488;">{total_transactions}</div>
            </div>
            <div class="kpi-card" style="flex: 1; min-width: 220px;">
                <div class="kpi-title">Average Transaction Value</div>
                <div class="kpi-value" style="color: #7c3aed;">₹{avg_transaction:,.2f}</div>
            </div>
            <div class="kpi-card" style="flex: 1; min-width: 220px;">
                <div class="kpi-title">Unique Customers</div>
                <div class="kpi-value" style="color: #ea580c;">{unique_customers}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )
    
    # Category analysis
    st.subheader("Sales by Category")
    category_sales = df.groupby('category')['total_amount'].sum().reset_index()
    fig1 = px.pie(category_sales, values='total_amount', names='category', 
                  title='Sales Distribution by Category',
                  color_discrete_sequence=px.colors.qualitative.Pastel)
    fig1 = style_plotly_fig(fig1)
    st.plotly_chart(fig1, use_container_width=True)
    
    # Regional analysis
    st.subheader("Regional Performance")
    regional_sales = df.groupby('region')['total_amount'].sum().reset_index()
    fig2 = px.bar(regional_sales, x='region', y='total_amount', title='Sales by Region', 
                  color='region', text='total_amount',
                  color_discrete_sequence=px.colors.qualitative.Safe)
    fig2.update_traces(texttemplate='₹%{text:,.0f}', textposition='outside')
    fig2 = style_plotly_fig(fig2)
    st.plotly_chart(fig2, use_container_width=True)
    
    # Time series analysis
    st.subheader("Daily Sales Trend")
    df['transaction_date'] = pd.to_datetime(df['transaction_date'])
    daily_sales = df.groupby('transaction_date')['total_amount'].sum().reset_index()
    fig3 = px.line(daily_sales, x='transaction_date', y='total_amount', 
                   title='Daily Sales Trend', markers=True)
    fig3.update_traces(line=dict(color='#2563eb', width=2), marker=dict(size=6))
    fig3 = style_plotly_fig(fig3)
    st.plotly_chart(fig3, use_container_width=True)

# Recommendations Engine
def generate_recommendations():
    st.subheader("💡 Smart Inventory & Sales Intelligence")

    df = load_processed_data()

    if df.empty:
        st.warning("No data available for recommendations!")
        return

    df['transaction_date'] = pd.to_datetime(df['transaction_date'])

    # ── Compute time span of data for velocity calculations ──────────────────
    date_span_days = max((df['transaction_date'].max() - df['transaction_date'].min()).days, 1)

    # ── Per-product aggregations ─────────────────────────────────────────────
    prod_stats = df.groupby(['product_id', 'product_name', 'category']).agg(
        total_revenue=('total_amount', 'sum'),
        total_qty=('quantity', 'sum'),
        order_count=('transaction_id', 'count')
    ).reset_index()

    prod_stats['daily_unit_velocity'] = prod_stats['total_qty'] / date_span_days
    prod_stats['avg_unit_price']      = prod_stats['total_revenue'] / prod_stats['total_qty'].replace(0, 1)

    # ── Per-category aggregations ────────────────────────────────────────────
    cat_stats = df.groupby('category').agg(
        total_revenue=('total_amount', 'sum'),
        total_qty=('quantity', 'sum'),
        order_count=('transaction_id', 'count')
    ).reset_index().sort_values('total_revenue', ascending=False)

    # ── Forecast: 30-day projected demand per product ────────────────────────
    forecast_days = 30
    prod_stats['projected_demand_30d'] = (prod_stats['daily_unit_velocity'] * forecast_days).round(0).astype(int)

    # Restock threshold: needs reorder if projected demand > some buffer (1.2x)
    RESTOCK_BUFFER = 1.2
    prod_stats['restock_qty_needed'] = (prod_stats['projected_demand_30d'] * RESTOCK_BUFFER).round(0).astype(int)

    # ── Classify products ────────────────────────────────────────────────────
    velocity_mean = prod_stats['daily_unit_velocity'].mean()
    velocity_std  = prod_stats['daily_unit_velocity'].std()

    def classify(row):
        v = row['daily_unit_velocity']
        if v >= velocity_mean + velocity_std:
            return "🔥 Hot Seller"
        elif v >= velocity_mean:
            return "✅ Good Seller"
        elif v >= velocity_mean - velocity_std:
            return "⚠️ Slow Mover"
        else:
            return "❌ Dead Stock"

    prod_stats['status'] = prod_stats.apply(classify, axis=1)

    # ── Top sellers ──────────────────────────────────────────────────────────
    top_sellers   = prod_stats[prod_stats['status'].isin(["🔥 Hot Seller", "✅ Good Seller"])].sort_values('total_revenue', ascending=False)
    dead_stock    = prod_stats[prod_stats['status'] == "❌ Dead Stock"].sort_values('total_qty')
    slow_movers   = prod_stats[prod_stats['status'] == "⚠️ Slow Mover"].sort_values('total_qty')
    restock_alert = prod_stats[prod_stats['projected_demand_30d'] > 0].sort_values('projected_demand_30d', ascending=False).head(10)

    # ── Database save ─────────────────────────────────────────────────────────
    conn = get_db_connection()
    if conn:
        cursor = conn.cursor()
        cursor.execute("TRUNCATE TABLE analytics_table")
        insert_query = """
        INSERT INTO analytics_table
        (analysis_type, analysis_date, metric_name, metric_value, category, recommendations, confidence_score)
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        """
        rows_to_insert = []
        today = datetime.now().date()

        for _, r in top_sellers.head(5).iterrows():
            rows_to_insert.append((
                "Hot Product", today, r['product_name'],
                float(r['total_revenue']), r['category'],
                f"High demand – {r['daily_unit_velocity']:.1f} units/day. "
                f"Restock {r['restock_qty_needed']} units for next 30 days.",
                0.90
            ))
        for _, r in dead_stock.iterrows():
            rows_to_insert.append((
                "Dead Stock", today, r['product_name'],
                float(r['total_revenue']), r['category'],
                f"Only {r['total_qty']} units sold in {date_span_days} days. "
                f"Consider discontinuing or heavy discounting.",
                0.80
            ))
        for _, r in slow_movers.iterrows():
            rows_to_insert.append((
                "Slow Mover", today, r['product_name'],
                float(r['total_revenue']), r['category'],
                f"Below-average velocity ({r['daily_unit_velocity']:.2f} units/day). "
                f"Run promotions to clear stock.",
                0.75
            ))
        for _, r in cat_stats.iterrows():
            rows_to_insert.append((
                "Category Performance", today, r['category'],
                float(r['total_revenue']), r['category'],
                f"₹{r['total_revenue']:,.0f} revenue, {r['total_qty']} units sold across {r['order_count']} orders.",
                0.85
            ))

        cursor.executemany(insert_query, rows_to_insert)
        conn.commit()
        cursor.close()
        conn.close()

    # ── Text Notifications ────────────────────────────────────────────────────
    st.markdown("### 🔔 Comprehensive Business Insights")
    
    # Identify patterns
    top_3_products = top_sellers.head(3)
    dead_3_products = dead_stock.head(3)
    
    regional_performance = df.groupby('region')['total_amount'].sum().sort_values(ascending=False)
    best_region = regional_performance.index[0] if not regional_performance.empty else "N/A"
    worst_region = regional_performance.index[-1] if not regional_performance.empty else "N/A"
    
    payment_methods = df.groupby('payment_method')['total_amount'].sum().sort_values(ascending=False)
    top_payment = payment_methods.index[0] if not payment_methods.empty else "N/A"

    # Display insights - Split per item
    for _, row in top_3_products.iterrows():
        st.success(f"📈 **High Demand Alert:** **{row['product_name']}** is flying off the shelves! You urgently need to restock **{row['restock_qty_needed']} units** to meet the 30-day projected demand.")
        
    top_category = cat_stats.iloc[0] if not cat_stats.empty else None
    if top_category is not None:
        st.info(f"🏆 **Category Champion:** **{top_category['category']}** is driving the most revenue (₹{top_category['total_revenue']:,.2f}). Consider expanding this product line or cross-selling these items with slower-moving categories.")

    for _, row in dead_3_products.iterrows():
        st.error(f"⚠️ **Dead Stock Warning:** **{row['product_name']}** is barely moving (only {row['total_qty']} sold). Consider heavy discounting, bundling with hot items, or discontinuing to clear inventory space.")

    st.warning(f"🌍 **Regional Variance:** **{best_region}** is your strongest market, while **{worst_region}** is lagging behind. Consider shifting marketing budget towards {worst_region} or running localized promotions.")
    
    st.info(f"💳 **Payment Preference:** **{top_payment}** is the preferred payment method for your high-value orders. Make sure the checkout experience for this method is frictionless to prevent cart abandonment.")

    # ══════════════════════════════════════════════════════════════════════════
    # ── SECTION 1: Category Performance ──────────────────────────────────────
    # ══════════════════════════════════════════════════════════════════════════
    st.markdown("---")
    st.markdown("### 📦 Category Performance")
    col_a, col_b = st.columns(2)
    with col_a:
        fig_cat_rev = px.bar(
            cat_stats, x='category', y='total_revenue',
            title="Revenue by Category",
            color='total_revenue',
            color_continuous_scale=px.colors.sequential.Blues,
            labels={'total_revenue': 'Revenue (₹)', 'category': 'Category'}
        )
        fig_cat_rev.update_traces(texttemplate='₹%{y:,.0f}', textposition='outside')
        st.plotly_chart(style_plotly_fig(fig_cat_rev), use_container_width=True)
    with col_b:
        fig_cat_qty = px.bar(
            cat_stats, x='category', y='total_qty',
            title="Units Sold by Category",
            color='total_qty',
            color_continuous_scale=px.colors.sequential.Greens,
            labels={'total_qty': 'Units Sold', 'category': 'Category'}
        )
        fig_cat_qty.update_traces(texttemplate='%{y}', textposition='outside')
        st.plotly_chart(style_plotly_fig(fig_cat_qty), use_container_width=True)

    # Category table
    cat_display = cat_stats.rename(columns={
        'category': 'Category', 'total_revenue': 'Revenue (₹)',
        'total_qty': 'Units Sold', 'order_count': 'Orders'
    })
    cat_display['Revenue (₹)'] = cat_display['Revenue (₹)'].map('₹{:,.2f}'.format)
    st.dataframe(cat_display, use_container_width=True)

    # ══════════════════════════════════════════════════════════════════════════
    # ── SECTION 2: Product Velocity – Top Sellers ─────────────────────────────
    # ══════════════════════════════════════════════════════════════════════════
    st.markdown("---")
    st.markdown("### 🔥 Top Selling Products")
    top10 = prod_stats.sort_values('total_revenue', ascending=False).head(10)
    fig_top = px.bar(
        top10, x='total_revenue', y='product_name', orientation='h',
        title="Top 10 Products by Revenue",
        color='daily_unit_velocity',
        color_continuous_scale=px.colors.sequential.Plasma,
        labels={'total_revenue': 'Revenue (₹)', 'product_name': 'Product',
                'daily_unit_velocity': 'Units/Day'}
    )
    fig_top.update_traces(texttemplate='₹%{x:,.0f}', textposition='outside')
    st.plotly_chart(style_plotly_fig(fig_top), use_container_width=True)

    # ══════════════════════════════════════════════════════════════════════════
    # ── SECTION 3: Restock Intelligence ──────────────────────────────────────
    # ══════════════════════════════════════════════════════════════════════════
    st.markdown("---")
    st.markdown("### 🔁 Restock Intelligence – Next 30 Days")
    st.caption(
        f"Based on average daily sales velocity over the past **{date_span_days} days**. "
        f"Restock quantity includes a **20% safety buffer**."
    )
    restock_display = restock_alert[[
        'product_name', 'category', 'total_qty', 'daily_unit_velocity',
        'projected_demand_30d', 'restock_qty_needed', 'status'
    ]].rename(columns={
        'product_name':        'Product',
        'category':            'Category',
        'total_qty':           'Sold So Far',
        'daily_unit_velocity': 'Units/Day',
        'projected_demand_30d':'30-Day Demand',
        'restock_qty_needed':  'Restock Needed',
        'status':              'Status'
    })
    restock_display['Units/Day'] = restock_display['Units/Day'].round(2)

    # Colour rows by status
    def highlight_status(row):
        colour_map = {
            "🔥 Hot Seller": "background-color: rgba(239,68,68,0.12);",
            "✅ Good Seller": "background-color: rgba(34,197,94,0.10);",
            "⚠️ Slow Mover": "background-color: rgba(234,179,8,0.12);",
            "❌ Dead Stock": "background-color: rgba(148,163,184,0.12);"
        }
        status = row.get('Status', '')
        style = colour_map.get(status, '')
        return [style] * len(row)

    st.dataframe(
        restock_display.style.apply(highlight_status, axis=1),
        use_container_width=True
    )

    # Restock bar chart
    fig_restock = px.bar(
        restock_alert.head(10), x='product_name', y='restock_qty_needed',
        title="Units to Restock per Product (next 30 days)",
        color='status',
        color_discrete_map={
            "🔥 Hot Seller": "#ef4444",
            "✅ Good Seller": "#22c55e",
            "⚠️ Slow Mover": "#eab308",
            "❌ Dead Stock": "#94a3b8"
        },
        labels={'restock_qty_needed': 'Units to Restock', 'product_name': 'Product', 'status': 'Status'}
    )
    fig_restock.update_traces(texttemplate='%{y}', textposition='outside')
    st.plotly_chart(style_plotly_fig(fig_restock), use_container_width=True)

    # ══════════════════════════════════════════════════════════════════════════
    # ── SECTION 4: Dead Stock & Slow Movers ──────────────────────────────────
    # ══════════════════════════════════════════════════════════════════════════
    st.markdown("---")
    st.markdown("### 🗑️ Poor Performers – Action Required")
    col_d, col_s = st.columns(2)

    with col_d:
        st.markdown("#### ❌ Dead Stock")
        st.caption("Products far below average sales velocity. Consider discontinuing or aggressive clearance.")
        if not dead_stock.empty:
            dead_display = dead_stock[['product_name', 'category', 'total_qty', 'daily_unit_velocity']].rename(columns={
                'product_name': 'Product', 'category': 'Category',
                'total_qty': 'Total Sold', 'daily_unit_velocity': 'Units/Day'
            })
            dead_display['Units/Day'] = dead_display['Units/Day'].round(3)
            st.dataframe(dead_display, use_container_width=True)
        else:
            st.success("No dead stock detected!")

    with col_s:
        st.markdown("#### ⚠️ Slow Movers")
        st.caption("Products below average velocity. Consider bundling, discounting, or targeted campaigns.")
        if not slow_movers.empty:
            slow_display = slow_movers[['product_name', 'category', 'total_qty', 'daily_unit_velocity']].rename(columns={
                'product_name': 'Product', 'category': 'Category',
                'total_qty': 'Total Sold', 'daily_unit_velocity': 'Units/Day'
            })
            slow_display['Units/Day'] = slow_display['Units/Day'].round(3)
            st.dataframe(slow_display, use_container_width=True)
        else:
            st.success("No slow movers detected!")

    # Velocity scatter plot: all products mapped on revenue vs velocity
    st.markdown("---")
    st.markdown("### 📊 Product Velocity vs Revenue Map")
    st.caption("Each bubble is a product. Size = total units sold. Color = classification.")
    fig_scatter = px.scatter(
        prod_stats, x='daily_unit_velocity', y='total_revenue',
        size='total_qty', color='status', hover_name='product_name',
        hover_data={'category': True, 'total_qty': True,
                    'projected_demand_30d': True, 'daily_unit_velocity': ':.2f'},
        color_discrete_map={
            "🔥 Hot Seller": "#ef4444",
            "✅ Good Seller": "#22c55e",
            "⚠️ Slow Mover": "#eab308",
            "❌ Dead Stock": "#94a3b8"
        },
        title="Product Velocity vs Revenue (bubble size = units sold)",
        labels={'daily_unit_velocity': 'Avg Daily Units Sold',
                'total_revenue': 'Total Revenue (₹)', 'status': 'Classification'}
    )
    st.plotly_chart(style_plotly_fig(fig_scatter), use_container_width=True)

    # ── Actionable Summary Cards ──────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 📋 Actionable Summary")
    n_hot  = len(prod_stats[prod_stats['status'] == "🔥 Hot Seller"])
    n_good = len(prod_stats[prod_stats['status'] == "✅ Good Seller"])
    n_slow = len(prod_stats[prod_stats['status'] == "⚠️ Slow Mover"])
    n_dead = len(prod_stats[prod_stats['status'] == "❌ Dead Stock"])
    top_cat = cat_stats.iloc[0]['category'] if not cat_stats.empty else "N/A"
    top_prod = prod_stats.sort_values('total_revenue', ascending=False).iloc[0]['product_name']

    st.markdown(
        f"""
        <div style="display:flex;gap:1rem;flex-wrap:wrap;margin-bottom:1.5rem;">
            <div class="kpi-card" style="flex:1;min-width:180px;">
                <div class="kpi-title">🔥 Hot Sellers</div>
                <div class="kpi-value" style="color:#ef4444;">{n_hot}</div>
                <div style="font-size:0.78rem;color:#64748b;">Push marketing &amp; stock up</div>
            </div>
            <div class="kpi-card" style="flex:1;min-width:180px;">
                <div class="kpi-title">✅ Good Sellers</div>
                <div class="kpi-value" style="color:#22c55e;">{n_good}</div>
                <div style="font-size:0.78rem;color:#64748b;">Maintain current levels</div>
            </div>
            <div class="kpi-card" style="flex:1;min-width:180px;">
                <div class="kpi-title">⚠️ Slow Movers</div>
                <div class="kpi-value" style="color:#eab308;">{n_slow}</div>
                <div style="font-size:0.78rem;color:#64748b;">Discount / bundle offers</div>
            </div>
            <div class="kpi-card" style="flex:1;min-width:180px;">
                <div class="kpi-title">❌ Dead Stock</div>
                <div class="kpi-value" style="color:#94a3b8;">{n_dead}</div>
                <div style="font-size:0.78rem;color:#64748b;">Discontinue / clearance</div>
            </div>
            <div class="kpi-card" style="flex:1;min-width:180px;">
                <div class="kpi-title">🏆 Best Category</div>
                <div class="kpi-value" style="color:#7c3aed;font-size:1.2rem;">{top_cat}</div>
                <div style="font-size:0.78rem;color:#64748b;">Highest revenue category</div>
            </div>
            <div class="kpi-card" style="flex:1;min-width:180px;">
                <div class="kpi-title">⭐ #1 Product</div>
                <div class="kpi-value" style="color:#2563eb;font-size:1.1rem;">{top_prod}</div>
                <div style="font-size:0.78rem;color:#64748b;">Highest revenue product</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

# Main UI
def main():
    # Inject premium CSS styles with dynamic theme variable integration
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');
        
        /* Font styling */
        html, body, [data-testid="stAppViewContainer"], [class*="css"] {
            font-family: 'Outfit', sans-serif;
        }
        
        /* Premium Header Banner */
        .custom-header {
            background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
            padding: 2rem;
            border-radius: 16px;
            color: white;
            margin-bottom: 2rem;
            box-shadow: 0 10px 30px rgba(42, 82, 152, 0.15);
            text-align: center;
        }
        .custom-header h1 {
            font-weight: 800;
            margin: 0;
            font-size: 2.2rem;
            color: white !important;
            letter-spacing: -0.5px;
        }
        .custom-header p {
            margin: 0.5rem 0 0 0;
            font-size: 1rem;
            opacity: 0.9;
            color: rgba(255, 255, 255, 0.9) !important;
        }
        
        /* Custom KPI Cards */
        .kpi-card {
            background-color: var(--secondary-background-color, #ffffff);
            color: var(--text-color, #0f172a);
            border: 1px solid rgba(128, 128, 128, 0.15);
            padding: 1.5rem;
            border-radius: 16px;
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.05);
            transition: transform 0.3s ease, box-shadow 0.3s ease;
        }
        .kpi-card:hover {
            transform: translateY(-4px);
            box-shadow: 0 12px 30px rgba(0, 0, 0, 0.12);
            border-color: var(--primary-color, #2563eb);
        }
        .kpi-title {
            font-size: 0.85rem;
            text-transform: uppercase;
            color: #64748b;
            font-weight: 600;
            letter-spacing: 0.5px;
        }
        .kpi-value {
            font-size: 1.8rem;
            font-weight: 800;
            margin-top: 0.5rem;
        }
        </style>
        """,
        unsafe_allow_html=True
    )
    
    # Custom Header
    st.markdown(
        """
        <div class="custom-header">
            <h1>📊 SME ERP Data Mining & Analytics</h1>
            <p>Advanced data extraction, ETL pipelines, anomaly detection, and sales forecasting powered by ML</p>
        </div>
        """,
        unsafe_allow_html=True
    )
    
    # Initialize database tables
    init_database()
    
    # Sidebar
    st.sidebar.title("Navigation")
    option = st.sidebar.selectbox(
        "Choose Operation",
        ["View Raw Data", "Run ETL Pipeline", "Usage Analytics", "Anomaly Detection", "Sales Forecasting", "Recommendations", "Dashboard"]
    )
    
    if option == "View Raw Data":
        st.header("Raw ERP Data")
        df = load_raw_data()
        if not df.empty:
            st.dataframe(df)
            st.download_button("Download Raw Data (CSV)", df.to_csv(index=False), "raw_data.csv")
        else:
            st.warning("No raw data found!")
    
    elif option == "Run ETL Pipeline":
        run_etl_pipeline()
    
    elif option == "Usage Analytics":
        usage_analytics()
    
    elif option == "Anomaly Detection":
        detect_anomalies()
        # Display anomalies
        conn = get_db_connection()
        if conn:
            anomalies_df = pd.read_sql("SELECT * FROM anomaly_detection ORDER BY detected_date DESC", conn)
            if not anomalies_df.empty:
                st.subheader("Anomaly History")
                st.dataframe(anomalies_df)
    
    elif option == "Sales Forecasting":
        forecast_sales()
    
    elif option == "Recommendations":
        generate_recommendations()
    
    elif option == "Dashboard":
        st.header("Executive Dashboard")
        
        # Load data
        df = load_processed_data()
        
        if not df.empty:
            col1, col2 = st.columns([1, 1])
            
            with col1:
                # KPI Cards (Custom HTML)
                st.subheader("Key Performance Indicators")
                total_revenue = df['total_amount'].sum()
                total_orders = len(df)
                avg_order_value = total_revenue / total_orders if total_orders > 0 else 0
                
                st.markdown(
                    f"""
                    <div style="display: flex; flex-direction: column; gap: 1rem; margin-bottom: 2rem;">
                        <div class="kpi-card">
                            <div class="kpi-title">Total Revenue</div>
                            <div class="kpi-value" style="color: #2563eb;">₹{total_revenue:,.2f}</div>
                        </div>
                        <div class="kpi-card">
                            <div class="kpi-title">Total Orders</div>
                            <div class="kpi-value" style="color: #0d9488;">{total_orders}</div>
                        </div>
                        <div class="kpi-card">
                            <div class="kpi-title">Average Order Value</div>
                            <div class="kpi-value" style="color: #7c3aed;">₹{avg_order_value:,.2f}</div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            
            with col2:
                # Top Products
                st.subheader("Top 5 Products")
                top_products = df.groupby('product_name')['total_amount'].sum().sort_values(ascending=False).head(5)
                fig = px.bar(x=top_products.values, y=top_products.index, orientation='h', 
                             title="Top Products by Revenue",
                             labels={'x': 'Revenue (₹)', 'y': 'Product Name'},
                             color=top_products.values,
                             color_continuous_scale=px.colors.sequential.Viridis)
                fig = style_plotly_fig(fig)
                st.plotly_chart(fig, use_container_width=True)
            
            # Anomaly Alert
            anomalies = df[df['is_anomaly'] == True]
            if not anomalies.empty:
                st.warning(f"⚠️ {len(anomalies)} anomalies detected! Check Anomaly Detection section.")
        else:
            st.warning("Please run the ETL Pipeline first to generate processed data for the dashboard.")
    
    # Refresh button
    if st.sidebar.button("Refresh Data"):
        st.rerun()

if __name__ == "__main__":
    main()