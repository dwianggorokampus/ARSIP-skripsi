import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import DBSCAN, AgglomerativeClustering
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
import os
import warnings

warnings.filterwarnings('ignore')

# Setup Output
OUTPUT_DIR = "."
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

LOG_FILE = os.path.join(OUTPUT_DIR, "laporan_analisis_harian.txt")

def log_step(message):
    """Writes a message to the log file and console."""
    print(message)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(message + "\n\n")

# Clear previous log
with open(LOG_FILE, "w", encoding="utf-8") as f:
    f.write("=== DAILY ANALYSIS LOG (HARIAN): VIREN PEMPES DATASET ===\n\n")

try:
    # 1. Load Data
    log_step("### STEP 1: DATA LOADING")
    file_path = "../Dataset Viren Pempes.xlsx"
    log_step("Reading all sheets from Excel file...")
    
    all_sheets_raw = pd.read_excel(file_path, sheet_name=None, header=None)
    
    df_list = []
    for sheet_name, sheet_df_raw in all_sheets_raw.items():
        header_row_idx = None
        for i, row in sheet_df_raw.head(10).iterrows():
            row_values = [str(x).strip() for x in row.values if pd.notnull(x)]
            has_date = "Tanggal" in row_values
            has_item = "Jenis Item" in row_values or "Ukuran" in row_values
            
            if has_date and has_item:
                header_row_idx = i
                break
        
        if header_row_idx is not None:
            sheet_df = sheet_df_raw.iloc[header_row_idx+1:].copy()
            sheet_df.columns = sheet_df_raw.iloc[header_row_idx].values
            sheet_df.columns = [str(c).strip() for c in sheet_df.columns]
            
            rename_map = {'Ukuran': 'Jenis Item', 'Quanty': 'Qty', 'Amount': 'Total'}
            sheet_df = sheet_df.rename(columns=rename_map)
            
            cols_of_interest = ['Tanggal', 'Jenis Item', 'Qty', 'Total']
            found_cols = [c for c in cols_of_interest if c in sheet_df.columns]
            if len(found_cols) >= 3:
                temp_df = sheet_df[found_cols].copy()
                df_list.append(temp_df)
                log_step(f" - Loaded '{sheet_name}' (Shape: {temp_df.shape})")
            else:
                log_step(f" - Skipped '{sheet_name}': Missing columns.")
        else:
            log_step(f" - Skipped '{sheet_name}': No header found.")

    if not df_list:
        raise ValueError("No valid data found in any sheet!")
        
    df = pd.concat(df_list, ignore_index=True)
    df = df[[c for c in cols_of_interest if c in df.columns]]
    log_step(f"Total Combined Shape: {df.shape}")

    # 2. Preprocessing & Cleaning
    log_step("### STEP 2: PREPROCESSING")
    
    # Date Handling
    df['Tanggal'] = pd.to_datetime(df['Tanggal'], errors='coerce')
    df = df.dropna(subset=['Tanggal'])
    # Convert to string Date (YYYY-MM-DD)
    df['Date_Str'] = df['Tanggal'].dt.strftime('%Y-%m-%d')
    
    # Missing Value Handling (Imputation as requested)
    # Check for NaN in Qty (Raw Data)
    nan_qty = df['Qty'].isnull().sum()
    if nan_qty > 0:
        mean_qty = df['Qty'].mean()
        df['Qty'].fillna(mean_qty, inplace=True)
        log_step(f"Imputed {nan_qty} rows with NaN Qty using Mean ({mean_qty:.2f}).")
    
    # Handling Qty=0 in Raw Data (Request: "yg 0 0 gitu jg" -> treat like missing -> mean?)
    # Interpretation: If Qty is 0, replace with Mean? Or just leave it?
    # Usually 0 means 0 sales. The user said "yg 0 0 itu handling missing valuenya remove row for now" previously.
    # In this request: "yg missing value handlingnya sama pake mean aja, yg 0 0 gitu jg".
    # This implies 0 should also be treated as Mean (imputed) or removed?
    # "remove row for now" was the old request. 
    # "pake mean aja, yg 0 0 gitu jg" -> suggests Replace 0 with Mean.
    # Let's try replacing 0 with Mean.
    zero_mask = df['Qty'] == 0
    zero_count = zero_mask.sum()
    if zero_count > 0:
        mean_qty = df.loc[~zero_mask, 'Qty'].mean() # Mean of non-zeros
        df.loc[zero_mask, 'Qty'] = mean_qty
        log_step(f"Replaced {zero_count} rows with Qty=0 using Mean of non-zeros ({mean_qty:.2f}).")

    # Filter Invalid Items
    df = df[df['Jenis Item'] != 0]
    
    # Aggregation (Daily)
    pivot_df = df.pivot_table(index='Date_Str', columns='Jenis Item', values='Qty', aggfunc='sum', fill_value=0)
    
    # Ensure 5 items
    target_items = ['S', 'M', 'L', 'XL', 'XXL']
    pivot_df = pivot_df[[c for c in target_items if c in pivot_df.columns]]
    log_step(f"Aggregated Data Shape (Days): {pivot_df.shape}")

    # 3. Optimization Loop
    log_step("### STEP 3: OPTIMIZATION LOOP")
    
    scalers = {
        'StandardScaler': StandardScaler(),
        'MinMaxScaler': MinMaxScaler(),
        'RobustScaler': RobustScaler()
    }
    
    configs = []
    # Generate configurations
    for scaler_name, scaler_obj in scalers.items():
        for use_pca in [False, True]:
            for remove_outliers in [False, True]:
                configs.append({
                    'scaler_name': scaler_name,
                    'scaler': scaler_obj,
                    'use_pca': use_pca,
                    'remove_outliers': remove_outliers
                })
                
    best_score = -1
    best_config = None
    best_labels = None
    best_k = 2
    best_X = None
    best_pivot = None
    best_Z = None
    
    log_step(f"Testing {len(configs)} configurations...")
    
    for conf in configs:
        # Clone data
        X_curr = pivot_df.copy()
        pivot_curr = pivot_df.copy()
        
        # Outlier Removal (Day Level)
        if conf['remove_outliers']:
            # Use DBSCAN
            temp_scaler = conf['scaler']
            X_temp_scaled = temp_scaler.fit_transform(X_curr)
            
            # DBSCAN params: eps=0.5 (standard)
            db = DBSCAN(eps=0.5, min_samples=5) # min_samples=5 for daily data helps filtering noise
            preds = db.fit_predict(X_temp_scaled)
            
            # Keep anything that is NOT noise (-1)
            X_curr = X_curr[preds != -1]
            pivot_curr = pivot_curr[preds != -1]
            
            if len(X_curr) < 2: continue
            
        # Scaling
        X_scaled = conf['scaler'].fit_transform(X_curr)
        
        # PCA
        n_comps = X_scaled.shape[1]
        if conf['use_pca']:
            n_comps = min(X_scaled.shape[1], X_scaled.shape[0], 2)
            pca = PCA(n_components=n_comps)
            X_final = pca.fit_transform(X_scaled)
        else:
            X_final = X_scaled
            
        # Clustering (Linkage)
        try:
            Z = linkage(X_final, method='ward')
        except Exception:
            continue
        
        # Score
        # Check k=2,3
        for k in range(2, 4): # Limit k to small numbers for actionable segments
            labels = fcluster(Z, k, criterion='maxclust')
            try:
                score = silhouette_score(X_final, labels)
                if score > best_score:
                    best_score = score
                    best_config = conf
                    best_config['k'] = k
                    best_labels = labels
                    best_X = X_final
                    best_pivot = pivot_curr
                    best_Z = Z
            except:
                pass

    # 4. Final Results
    log_step("### STEP 4: BEST STRATEGY SELECTED")
    log_step(f"Winning Score: {best_score:.4f} (k={best_config['k']})")
    log_step("Strategy Details:")
    log_step(f"- 1. Imputation: Mean (applied to NaNs and 0s).")
    log_step(f"- 2. Outlier Removal (Days): {'YES (DBSCAN)' if best_config['remove_outliers'] else 'NO'}.")
    log_step(f"- 3. Scaler: {best_config['scaler_name']}.")
    log_step(f"- 4. PCA: {'YES' if best_config['use_pca'] else 'NO'}.")
    
    # Generate Plots for Winner
    # Dendrogram (Truncated)
    plt.figure(figsize=(15, 7)) # Wide plot
    plt.title(f"Dendrogram (Daily Analysis - Truncated)\nBest Strategy: {best_config['scaler_name']} + {'PCA' if best_config['use_pca'] else 'No PCA'}")
    plt.xlabel("Clusters (Days)")
    plt.ylabel("Distance")
    # Truncate mode: condense tree above 'p' levels or 'lastp' merged clusters
    dendrogram(best_Z, truncate_mode='lastp', p=30, show_leaf_counts=True, leaf_rotation=90)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "dendrogram_harian.png"))
    plt.close()
    
    # Save CSV
    best_pivot['Cluster'] = best_labels
    best_pivot.to_csv(os.path.join(OUTPUT_DIR, "hasil_clustering_harian.csv"))
    
    # Insights
    log_step("\n### STEP 5: INSIGHTS")
    insight_msg = ""
    for c in sorted(best_pivot['Cluster'].unique()):
        days = best_pivot[best_pivot['Cluster'] == c].index.tolist()
        insight_msg += f"- Cluster {c} ({len(days)} Days)\n"
        # Stats
        stats = best_pivot[best_pivot['Cluster'] == c].drop('Cluster', axis=1).mean()
        insight_msg += f"  Avg Dates Profile: {stats.to_dict()}\n"
        if len(days) < 20:
             insight_msg += f"  Dates: {days}\n"
        else:
             insight_msg += f"  First 5 Dates: {days[:5]} ...\n"
        
    log_step(insight_msg)
    log_step("Final optimized daily analysis complete.")

except Exception as e:
    log_step(f"CRITICAL ERROR: {str(e)}")
    raise e
