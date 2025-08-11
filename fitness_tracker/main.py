# fitness_analysis_fixed.py
import warnings
warnings.filterwarnings("ignore")

import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.model_selection import cross_val_score

# ---------- Config ----------
FILE_PATH = r"C:\Users\Muttaki\Downloads\archive (1)\Fitness_Tracker_Data.csv"   # uploaded file path
RANDOM_STATE = 42
MAX_PLOT_FEATURES = 8      # number of features to show in pairplot etc.
TSNE_SAMPLE = 1500         # sample size for t-SNE to keep it reasonable
SCALE_FEATURES = True      # whether to StandardScale numeric features
REMOVE_OUTLIERS = False    # set True to remove extreme outliers (IQR method)
OUTLIER_IQR_FACTOR = 1.5

# ---------- Output directory ----------
output_dir = os.path.join(os.getcwd(), "outputs")
os.makedirs(output_dir, exist_ok=True)
print(f"Outputs will be saved to: {output_dir}")

# ---------- Load data ----------
df = pd.read_csv(FILE_PATH)
print("Loaded dataset with shape:", df.shape)
print(df.info())
print(df.head())

# ---------- Column detection ----------
num_cols = df.select_dtypes(include=['number']).columns.tolist()
cat_cols = df.select_dtypes(include=['object', 'category', 'bool']).columns.tolist()
print(f"\nDetected {len(num_cols)} numeric columns and {len(cat_cols)} categorical columns.")
print("Numeric columns:", num_cols)
print("Categorical columns:", cat_cols)

# ---------- Basic EDA ----------
print("\nNumeric summary:")
print(df[num_cols].describe().T)

print("\nCategorical columns frequency (top 10):")
for c in cat_cols:
    print(f"\n--- {c} ---")
    print(df[c].value_counts(dropna=False).head(10))

# ---------- Missing and infinite values treatment ----------
# Replace infinite with NaN
df.replace([np.inf, -np.inf], np.nan, inplace=True)

# Report missing
print("\nMissing values before filling:")
print(df.isnull().sum())

# Fill numeric with median, categorical with mode
for c in num_cols:
    median = df[c].median()
    df[c].fillna(median, inplace=True)
for c in cat_cols:
    df[c].fillna(df[c].mode()[0] if not df[c].mode().empty else 0, inplace=True)

print("\nMissing values after filling:")
print(df.isnull().sum())

# ---------- Optional: encode categorical columns (for clustering use numeric dummies) ----------
if cat_cols:
    # create encoded versions for analysis (label encoding for low-cardinality, else one-hot)
    encoded_cat = pd.DataFrame(index=df.index)
    for c in cat_cols:
        if df[c].nunique() <= 10:
            le = LabelEncoder()
            encoded_cat[c + '_enc'] = le.fit_transform(df[c].astype(str))
        else:
            # one-hot (may expand columns)
            dummies = pd.get_dummies(df[c].astype(str), prefix=c, drop_first=True)
            encoded_cat = pd.concat([encoded_cat, dummies], axis=1)
    # combine numeric and encoded categorical columns for unsupervised work
    data_for_analysis = pd.concat([df[num_cols].copy(), encoded_cat], axis=1)
else:
    data_for_analysis = df[num_cols].copy()

print("\nData used for analysis shape:", data_for_analysis.shape)

# ---------- Outlier detection (IQR) ----------
def detect_outliers_iqr(df_num, factor=1.5):
    outlier_mask = pd.Series(False, index=df_num.index)
    for col in df_num.columns:
        q1 = df_num[col].quantile(0.25)
        q3 = df_num[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - factor * iqr
        upper = q3 + factor * iqr
        outlier_mask = outlier_mask | (df_num[col] < lower) | (df_num[col] > upper)
    return outlier_mask

outliers = detect_outliers_iqr(data_for_analysis, OUTLIER_IQR_FACTOR)
print(f"\nDetected {outliers.sum()} outlier rows by IQR across features (flag only).")
if REMOVE_OUTLIERS:
    data_for_analysis = data_for_analysis.loc[~outliers].reset_index(drop=True)
    print("Removed outliers, new shape:", data_for_analysis.shape)

# ---------- Scaling ----------
if SCALE_FEATURES:
    scaler = StandardScaler()
    data_scaled = pd.DataFrame(scaler.fit_transform(data_for_analysis), columns=data_for_analysis.columns)
else:
    data_scaled = data_for_analysis.copy()

# ---------- EDA Visualizations ----------
sns.set(style="whitegrid")

# Histograms for numeric features
plt.figure(figsize=(12, 8))
for i, col in enumerate(num_cols[:12], 1):   # limit to first 12 to avoid huge figure
    plt.subplot((min(len(num_cols),12) // 3) + 1, 3, i)
    df[col].hist(bins=25, edgecolor='red')
    plt.title(col)
    plt.xlabel(col)
    plt.ylabel('Frequency')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "histograms_sample.png"))
plt.show()

# Boxplots for numeric features
plt.figure(figsize=(12, 6))
sns.boxplot(data=df[num_cols].sample(n=min(1000, len(df)), axis=0), orient='h')
plt.title("Boxplots for numeric columns (sampled rows)")
plt.savefig(os.path.join(output_dir, "boxplots_sample.png"))
plt.show()

# Correlation heatmap (numeric)
plt.figure(figsize=(10, 8))
corr = df[num_cols].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap='coolwarm', linewidths=0.3)
plt.title("Correlation heatmap (numeric columns)")
plt.savefig(os.path.join(output_dir, "correlation_heatmap.png"))
plt.show()

# Pairplot of top features by variance (up to MAX_PLOT_FEATURES)
top_by_var = df[num_cols].var().sort_values(ascending=False).head(MAX_PLOT_FEATURES).index.tolist()
if len(top_by_var) >= 2:
    sns.pairplot(df[top_by_var].dropna().sample(n=min(500, len(df))), diag_kind='kde', corner=True)
    plt.suptitle("Pairplot of top features by variance (sampled)", y=1.02)
    plt.savefig(os.path.join(output_dir, "pairplot_top_features.png"))
    plt.show()

# ---------- Correlation network (optional small graph) ----------
# Only show if not too many features
if len(num_cols) <= 20:
    plt.figure(figsize=(10, 10))
    # build adjacency matrix of correlations
    corr_mat = df[num_cols].corr().abs()
    # threshold to visualize only stronger correlations
    thresh = 0.5
    strong_pairs = np.where((corr_mat > thresh) & (corr_mat < 1.0))
    edges = list(zip(np.array(num_cols)[strong_pairs[0]], np.array(num_cols)[strong_pairs[1]]))
    if edges:
        import networkx as nx
        G = nx.Graph()
        G.add_nodes_from(num_cols)
        G.add_edges_from(edges)
        pos = nx.spring_layout(G, seed=RANDOM_STATE)
        nx.draw_networkx(G, pos, with_labels=True, node_size=600, font_size=8)
        plt.title("Correlation network (abs(corr) > 0.5)")
        plt.savefig(os.path.join(output_dir, "correlation_network.png"))
        plt.show()
    else:
        print("No strong correlations > 0.5 to build network.")

# ---------- Clustering ----------
# Choose number of clusters using elbow or silhouette heuristics
def choose_k_by_elbow(X, k_max=10):
    inertia = []
    ks = list(range(2, min(k_max, len(X)) + 1))
    for k in ks:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        inertia.append(km.fit(X).inertia_)
    return ks, inertia

ks, inertia = choose_k_by_elbow(data_scaled, k_max=8)
plt.figure(figsize=(6,4))
plt.plot(ks, inertia, marker='o')
plt.xlabel('k')
plt.ylabel('Inertia')
plt.title('Elbow plot for KMeans')
plt.savefig(os.path.join(output_dir, "elbow_plot.png"))
plt.show()

# We'll pick k as 3 by default or use silhouette to guide
k_default = 3 if 3 <= len(df) else 2
best_k = k_default
best_sil = -1
for k in range(2, min(8, len(df)) + 1):
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
    labels = km.fit_predict(data_scaled)
    sil = silhouette_score(data_scaled, labels)
    print(f"k={k}, silhouette={sil:.4f}")
    if sil > best_sil:
        best_sil = sil
        best_k = k

print(f"\nChosen number of clusters (by silhouette best): {best_k} (silhouette={best_sil:.4f})")

# Fit KMeans with chosen k
kmeans = KMeans(n_clusters=best_k, random_state=RANDOM_STATE, n_init=20)
clusters_km = kmeans.fit_predict(data_scaled)
data_scaled['cluster_km'] = clusters_km

# Visualize clusters on PCA 2D
pca = PCA(n_components=2, random_state=RANDOM_STATE)
X_pca = pca.fit_transform(data_scaled.drop(columns=['cluster_km']))
plt.figure(figsize=(8,6))
sns.scatterplot(x=X_pca[:,0], y=X_pca[:,1], hue=clusters_km, palette='Set2', s=50)
plt.title('KMeans clusters (PCA 2D projection)')
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.legend(title='cluster')
plt.savefig(os.path.join(output_dir, "kmeans_pca_projection.png"))
plt.show()

# Cluster quality metrics
sil = silhouette_score(data_scaled.drop(columns=['cluster_km']), clusters_km)
db = davies_bouldin_score(data_scaled.drop(columns=['cluster_km']), clusters_km)
print(f"\nKMeans cluster silhouette score: {sil:.4f}")
print(f"KMeans Davies-Bouldin score: {db:.4f}")

# Hierarchical clustering (Ward) and dendrogram (may be slow on large sets)
if len(data_scaled) <= 500:
    Z = linkage(data_scaled.drop(columns=['cluster_km']), method='ward')
    plt.figure(figsize=(12,6))
    dendrogram(Z, truncate_mode='lastp', p=30)
    plt.title('Hierarchical clustering dendrogram (truncated)')
    plt.savefig(os.path.join(output_dir, "hierarchical_dendrogram.png"))
    plt.show()
    clusters_hc = fcluster(Z, t=best_k, criterion='maxclust')
else:
    print("Skipping hierarchical dendrogram (too many samples).")
    clusters_hc = None

# ---------- Use clusters as pseudo-target to get feature importances ----------
rf_feats = data_scaled.drop(columns=['cluster_km']).columns
rf = RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE)
rf.fit(data_scaled[rf_feats], clusters_km)
importances = pd.Series(rf.feature_importances_, index=rf_feats).sort_values(ascending=False)
print("\nTop feature importances from RandomForest (predicting cluster labels):")
print(importances.head(20))

plt.figure(figsize=(8, max(4, len(importances.head(15))/2)))
sns.barplot(x=importances.head(15).values, y=importances.head(15).index)
plt.title('Top 15 feature importances (RandomForest on clusters)')
plt.xlabel('Importance')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "feature_importances_top15.png"))
plt.show()

# Cross-validated score for RF predicting clusters (sanity)
cv_scores = cross_val_score(rf, data_scaled[rf_feats], clusters_km, cv=min(5, len(data_scaled)))
print(f"\nRandomForest CV accuracy (predicting cluster labels): mean={cv_scores.mean():.3f}, std={cv_scores.std():.3f}")

# ---------- Dimensionality reduction: PCA explained variance + PCA 2D & t-SNE ----------
# PCA explained variance
pca_full = PCA().fit(data_scaled[rf_feats])
explained = pca_full.explained_variance_ratio_
plt.figure(figsize=(8,4))
plt.plot(np.cumsum(explained)*100, marker='o')
plt.xlabel('Number of Components')
plt.ylabel('Cumulative Explained Variance (%)')
plt.title('PCA Cumulative Explained Variance')
plt.grid(True)
plt.savefig(os.path.join(output_dir, "pca_explained_variance.png"))
plt.show()

# PCA 2D colored by cluster
pca2 = PCA(n_components=2, random_state=RANDOM_STATE)
X_pca2 = pca2.fit_transform(data_scaled[rf_feats])
plt.figure(figsize=(8,6))
sns.scatterplot(x=X_pca2[:,0], y=X_pca2[:,1], hue=clusters_km, palette='Set2', s=50)
plt.title('PCA 2D colored by KMeans clusters')
plt.savefig(os.path.join(output_dir, "pca2_colored_clusters.png"))
plt.show()

# t-SNE (sample if large)
tsne_sample_df = data_scaled[rf_feats]
if len(tsne_sample_df) > TSNE_SAMPLE:
    tsne_sample_df = tsne_sample_df.sample(TSNE_SAMPLE, random_state=RANDOM_STATE)
    sample_labels = clusters_km[tsne_sample_df.index]
else:
    sample_labels = clusters_km

tsne = TSNE(n_components=2, random_state=RANDOM_STATE, perplexity=30, n_iter=1000)
X_tsne = tsne.fit_transform(tsne_sample_df)
plt.figure(figsize=(8,6))
sns.scatterplot(x=X_tsne[:,0], y=X_tsne[:,1], hue=sample_labels, palette='Set2', s=50)
plt.title('t-SNE projection colored by KMeans clusters (sampled)')
plt.savefig(os.path.join(output_dir, "tsne_clusters_sampled.png"))
plt.show()

# ---------- Relationship analysis examples (fitness metrics) ----------
pairs_to_check = [
    ('Steps', 'Calories'),
    ('ActiveMinutes', 'Calories'),
    ('Steps', 'ActiveMinutes'),
    ('AvgHeartRate', 'Calories'),
]
for a, b in pairs_to_check:
    if a in df.columns and b in df.columns:
        corr = df[a].corr(df[b])
        print(f"\nCorrelation {a} vs {b}: {corr:.4f}")
        plt.figure(figsize=(6,4))
        sns.scatterplot(x=df[a], y=df[b], alpha=0.6)
        plt.title(f"{a} vs {b} (corr={corr:.2f})")
        plt.savefig(os.path.join(output_dir, f"relation_{a}_vs_{b}.png"))
        plt.show()
    else:
        pass

# --- Added: Time Series / Trend Analysis ---
time_cols = df.select_dtypes(include=['datetime', 'datetime64']).columns.tolist()
if not time_cols:
    # Attempt automatic datetime parsing on any column
    for c in df.columns:
        try:
            df[c] = pd.to_datetime(df[c])
            time_cols.append(c)
            print(f"Parsed column '{c}' as datetime.")
            break
        except Exception:
            continue

if time_cols:
    ts_col = time_cols[0]
    print(f"\nPerforming time series analysis on column: {ts_col}")
    df_sorted = df.sort_values(ts_col)
    daily_counts = df_sorted.set_index(ts_col).resample('D').size()
    plt.figure(figsize=(12, 6))
    daily_counts.plot()
    plt.title(f'Daily record counts over time ({ts_col})')
    plt.xlabel('Date')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "time_series_daily_counts.png"))
    plt.show()
else:
    print("\nNo datetime column found for time series analysis.")

# --- Added: Feature Engineering ---
if ('Steps' in df.columns) and ('Calories' in df.columns):
    if 'steps_to_calories_ratio' not in df.columns:
        df['steps_to_calories_ratio'] = df['Steps'] / (df['Calories'] + 1)  # avoid zero division
        print("Added feature: steps_to_calories_ratio")

    if 'steps_diff' not in df.columns:
        df['steps_diff'] = df['Steps'].diff().fillna(0)
        print("Added feature: steps_diff")

    if 'steps_rolling_mean_7' not in df.columns:
        df['steps_rolling_mean_7'] = df['Steps'].rolling(window=7).mean().fillna(method='bfill')
        print("Added feature: steps_rolling_mean_7")

# --- Added: Comparative Analysis by Clusters ---
if 'cluster_km' in data_scaled.columns:
    df_with_cluster = df.copy()
    df_with_cluster['cluster_km'] = data_scaled['cluster_km'].values

    for feat in num_cols:
        plt.figure(figsize=(8, 4))
        sns.boxplot(x='cluster_km', y=feat, data=df_with_cluster)
        plt.title(f'Distribution of {feat} by KMeans Cluster')
        plt.xlabel('Cluster')
        plt.ylabel(feat)
        plt.tight_layout()
        fname = f"boxplot_{feat}_by_cluster.png"
        plt.savefig(os.path.join(output_dir, fname))
        plt.show()
else:
    print("\nNo cluster labels found for comparative analysis by cluster.")

# ---------- Save some summary outputs ----------
summary = {
    'n_rows': int(len(df)),
    'n_numeric': len(num_cols),
    'n_categorical': len(cat_cols),
    'chosen_k': int(best_k),
    'kmeans_silhouette': float(sil),
    'kmeans_davies_bouldin': float(db)
}
print("\nSummary:", summary)

# Export top importances to CSV in outputs/
importances.head(50).to_csv(os.path.join(output_dir, "fitness_feature_importances.csv"), index=True)
print(f"Saved top feature importances to {os.path.join(output_dir, 'fitness_feature_importances.csv')}")

# Save summary JSON
with open(os.path.join(output_dir, "analysis_summary.json"), "w") as f:
    json.dump(summary, f, indent=2)
print(f"Saved summary to {os.path.join(output_dir, 'analysis_summary.json')}")

# Done
print("\nAnalysis complete. All outputs located in:", output_dir)
