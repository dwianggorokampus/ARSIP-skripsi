import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import DBSCAN, AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
import os

# Setup Output
OUTPUT_DIR = "."
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

LOG_FILE = os.path.join(OUTPUT_DIR, "laporan_analisis.txt")

def log_step(message):
    """Writes a message to the log file and console."""
    print(message)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(message + "\n\n")

# Clear previous log
with open(LOG_FILE, "w", encoding="utf-8") as f:
    f.write("=== ANALYSIS LOG: VIREN PEMPES DATASET ===\n\n")

try:
    # 1. Load Data
    log_step("### STEP 1: DATA LOADING")
    file_path = "../Dataset Viren Pempes.xlsx"
    # Read with header=3 based on inspection (Row index 3 contains Tanggal, Jenis Item...)
    df = pd.read_excel(file_path, header=3)
    log_step(f"Columns found: {df.columns.tolist()}")
    log_step(f"Successfully loaded '{file_path}'. Initial shape: {df.shape}")
    
    # Select relevant columns
    cols_of_interest = ['Tanggal', 'Jenis Item', 'Qty', 'Total']
    # Check if they exist
    existing_cols = [c for c in cols_of_interest if c in df.columns]
    df = df[existing_cols]
    log_step(f"Selected columns: {existing_cols}")

    # 2. Missing Value Handling
    log_step("### STEP 2: MISSING VALUE HANDLING")
    initial_rows = len(df)
    # User rule: "yg 0 0 itu handling missing valuenya remove row for now"
    # Assuming '0 0' refers to Qty being 0.
    df_clean = df[df['Qty'] != 0].copy()
    df_clean = df_clean.dropna(subset=['Qty', 'Jenis Item'])
    
    # FILTER: Remove invalid Jenis Item (e.g. 0)
    df_clean = df_clean[df_clean['Jenis Item'] != 0]

    rows_removed = initial_rows - len(df_clean)
    log_step(f"Removed {rows_removed} rows where Qty was 0 or Item was invalid. New shape: {df_clean.shape}")

    # 3. Outlier Detection (DBSCAN)
    log_step("### STEP 3: OUTLIER DETECTION (DBSCAN)")
    # Using Qty for outlier detection
    X_outlier = df_clean[['Qty']].values
    
    # DBSCAN parameters (eps=0.5, min_samples=5 is standard, but for 1D discrete data like Qty, 
    # we might need adjustment. Let's assume Qty shouldn't be too far from dense areas)
    # However, Qty is often integer. Let's start with a safe guess or adaptive.
    # Since user didn't specify params, we'll try to find 'extreme' Qty values.
    # Common approach: eps=std_dev? Let's use eps=10 (assuming qty difference of 10 is significant?)
    # or just use sklearn defaults but scaled.
    scaler_outlier = StandardScaler()
    X_outlier_scaled = scaler_outlier.fit_transform(X_outlier)
    
    dbscan = DBSCAN(eps=0.5, min_samples=5) 
    outlier_labels = dbscan.fit_predict(X_outlier_scaled)
    
    # -1 is noise
    n_outliers = list(outlier_labels).count(-1)
    df_clean['Outlier_Label'] = outlier_labels
    
    # Remove outliers
    df_final_tx = df_clean[df_clean['Outlier_Label'] != -1].copy()
    
    log_step(f"DBSCAN detected {n_outliers} outlier transactions (Label -1).")
    log_step(f"Outlier transactions were removed. Final transaction count: {len(df_final_tx)}")

    # 4. Feature Aggregation
    log_step("### STEP 4: FEATURE AGGREGATION")
    # "Buat objeknya jd jenis item(5 biji)" -> Group by 'Jenis Item'
    # "featurenya di tambahin rata2 etc"
    agg_funcs = {
        'Qty': ['mean', 'sum', 'std', 'count']
    }
    
    # If 'Total' exists, add it too
    if 'Total' in df_final_tx.columns:
        agg_funcs['Total'] = ['mean', 'sum']

    df_grouped = df_final_tx.groupby('Jenis Item').agg(agg_funcs)
    
    # Flatten columns
    df_grouped.columns = ['_'.join(col).strip() for col in df_grouped.columns.values]
    
    # Handle NaN in Std if only 1 item
    df_grouped = df_grouped.fillna(0)
    
    log_step(f"Aggregated data into {len(df_grouped)} items/objects (Rows).")
    log_step(f"Features created: {df_grouped.columns.tolist()}")
    log_step("Data Preview:\n" + str(df_grouped))

    # 5. Preprocessing & PCA
    log_step("### STEP 5: PREPROCESSING & PCA")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_grouped)
    
    # PCA
    # With only 5 samples, max components = 5. 
    # User asked for PCA, so we'll transform it.
    pca = PCA(n_components=min(len(df_grouped), 2)) # 2 components for visual/simplicity
    X_pca = pca.fit_transform(X_scaled)
    
    log_step(f"Applied PCA. Reduced from {X_scaled.shape[1]} features to {X_pca.shape[1]} components.")
    log_step(f"Explained Variance Ratio: {pca.explained_variance_ratio_}")

    # 6. Evaluation (Elbow Method & Silhouette)
    log_step("### STEP 6: EVALUATION (ELBOW & SILHOUETTE)")
    
    # For Hierarchical Clustering, "Elbow Method" isn't standard like K-Means, 
    # but we can look at the change in Linkage distance.
    # Linkage Matrix
    Z = linkage(X_pca, method='ward')
    
    # Plot Dendrogram
    plt.figure(figsize=(10, 5))
    plt.title("Dendrogram (Hierarchical Clustering)")
    plt.xlabel("Jenis Item")
    plt.ylabel("Euclidean Distances")
    dn = dendrogram(Z, labels=df_grouped.index, leaf_rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "dendrogram.png"))
    plt.close()
    log_step(f"Generated Dendrogram saved to {os.path.join(OUTPUT_DIR, 'dendrogram.png')}")

    # "Elbow Method" simulation for Hierarchical:
    # Look at the last few merges.
    last = Z[-10:, 2]
    last_rev = last[::-1]
    idxs = range(1, len(last_rev) + 1)
    
    plt.figure(figsize=(8, 4))
    plt.plot(idxs, last_rev, marker='o')
    plt.title("Elbow Method (Linkage Distance)")
    plt.xlabel("Number of Clusters")
    plt.ylabel("Distance (Ward)")
    plt.xticks(idxs)
    plt.grid()
    plt.savefig(os.path.join(OUTPUT_DIR, "elbow_method.png"))
    plt.close()
    log_step(f"Generated Elbow Method plot saved to {os.path.join(OUTPUT_DIR, 'elbow_method.png')}")

    # Silhouette Score Analysis
    best_score = -1
    best_k = 2
    
    log_step("Calculating Silhouette Scores for k=2 to 4:")
    for k in range(2, min(5, len(df_grouped))): # k must be < n_samples
        labels = fcluster(Z, k, criterion='maxclust')
        score = silhouette_score(X_pca, labels)
        log_step(f"  k={k}: Silhouette Score = {score:.4f}")
        
        if score > best_score:
            best_score = score
            best_k = k
            
    log_step(f"Best k based on Silhouette Score: {best_k}")
    
    # Final Clustering with Best k
    final_labels = fcluster(Z, best_k, criterion='maxclust')
    df_grouped['Cluster'] = final_labels
    
    # Insight Generation
    log_step("### STEP 7: INSIGHTS & INTERPRETATION")
    
    insight_msg = "Insights from Analysis:\n"
    insight_msg += f"- The 5 distinct items were grouped into {best_k} clusters.\n"
    
    # Describe clusters
    for c in sorted(df_grouped['Cluster'].unique()):
        items_in_cluster = df_grouped[df_grouped['Cluster'] == c].index.tolist()
        insight_msg += f"- Cluster {c}: Contains {items_in_cluster}.\n"
        # Calculate avg stats for this cluster
        cluster_mean_qty = df_grouped.loc[df_grouped['Cluster'] == c, 'Qty_mean'].mean()
        insight_msg += f"  (Average Mean Qty: {cluster_mean_qty:.2f})\n"

    # Dendrogram Insight (Heuristic)
    # The items that are merged first (lowest height in dendrogram) are most similar.
    # We can inspect the linkage matrix Z to see the first merge.
    # Z format: [idx1, idx2, distance, sample_count]
    # Indices 0..4 are the original items.
    
    idx1 = int(Z[0][0])
    idx2 = int(Z[0][1])
    # Map index back to item name
    item1 = df_grouped.index[idx1]
    item2 = df_grouped.index[idx2]
    
    insight_msg += f"\n- Dendrogram Observation: The most similar items (merged first) are '{item1}' and '{item2}' with a distance of {Z[0][2]:.4f}.\n"
    
    log_step(insight_msg)
    
    # Save Final Data
    df_grouped.to_csv(os.path.join(OUTPUT_DIR, "hasil_clustering.csv"))
    log_step(f"Final clustered data saved to {os.path.join(OUTPUT_DIR, 'hasil_clustering.csv')}")

except Exception as e:
    log_step(f"CRITICAL ERROR: {str(e)}")
    raise e
