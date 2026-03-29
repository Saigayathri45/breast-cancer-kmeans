# breast_cancer_kmeans.py
# Author: Ravi Kumar (replace with your name)
# Date: March 2026
#
# This script applies K-Means clustering on the Wisconsin Breast Cancer
# Diagnostic dataset. The goal is to see if we can separate malignant
# and benign tumors using just 3 morphological features — without any
# labeled training data. Useful for hospitals that don't have annotated
# biopsy records.
#
# Dataset: Wisconsin Breast Cancer Diagnostic (WBCD)
# Source: sklearn.datasets — no download required, works out of the box
#
# Just run: python breast_cancer_kmeans.py
# That's it. No files to download, no zip to extract.

import pandas as pd
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, silhouette_score
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import mode
import warnings

# ignoring sklearn warnings that pop up during label alignment
warnings.filterwarnings('ignore')


# ------------------------------------------------------------
# 1. Load the dataset — directly from sklearn, no download needed
# ------------------------------------------------------------
# sklearn ships the Wisconsin Breast Cancer dataset by default.
# No zip file, no wdbc.data, nothing to download — it just works.
#
# One thing to note: sklearn labels 0 = malignant, 1 = benign
# which is the opposite of the original UCI convention.
# We flip it so 1 = malignant and 0 = benign, which is more
# intuitive and consistent with how the paper describes it.

data = load_breast_cancer()

df = pd.DataFrame(data.data, columns=data.feature_names)
df['Diagnosis'] = data.target

# flip labels to match standard medical convention
# 1 = malignant (positive case), 0 = benign (negative case)
df['Diagnosis'] = df['Diagnosis'].map({0: 1, 1: 0})

print("Dataset loaded successfully — no download needed.")
print(f"Total patients  : {len(df)}")
print(f"Malignant cases : {(df['Diagnosis'] == 1).sum()}")
print(f"Benign cases    : {(df['Diagnosis'] == 0).sum()}")
print()


# ------------------------------------------------------------
# 2. Select the 3 features we care about
# ------------------------------------------------------------
# We use radius, texture, and perimeter because these are the
# most clinically meaningful morphological measurements.
# Doctors actually look at these when reading biopsy slides,
# which makes our feature choice medically justifiable.
#
# mean radius    = average distance from center to perimeter
# mean texture   = standard deviation of grayscale pixel values
# mean perimeter = mean boundary length of the cell nucleus

X = df[['mean radius', 'mean texture', 'mean perimeter']].values
y = df['Diagnosis'].values  # 1 = malignant, 0 = benign

feature_names = ['Radius Mean', 'Texture Mean', 'Perimeter Mean']

print(f"Features selected: {feature_names}")
print()

# quick look at the raw numbers before we normalize them
stats_df = pd.DataFrame(X, columns=feature_names)
print("Feature statistics (before normalization):")
print(stats_df.describe().round(3))
print()


# ------------------------------------------------------------
# 3. Normalize the features
# ------------------------------------------------------------
# K-Means relies on euclidean distance, so features on very
# different scales will dominate unfairly. For example,
# perimeter values go up to ~190 while radius only goes to ~28.
# StandardScaler brings everything to mean=0 and std=1,
# so each feature contributes equally to the clustering.

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("Features normalized using StandardScaler.")
print()


# ------------------------------------------------------------
# 4. Elbow method — deciding the right value of K
# ------------------------------------------------------------
# We already expect K=2 since we have two classes (M and B),
# but we still run the elbow plot to justify this choice
# formally in the paper. Without this, a reviewer might ask
# "why did you pick K=2?" and we'd have no evidence.
#
# The elbow is the point where inertia stops dropping sharply —
# adding more clusters beyond that gives diminishing returns.

print("Running elbow method for K = 1 to 10...")

inertia = []
K_range = range(1, 11)

for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertia.append(km.inertia_)

plt.figure(figsize=(9, 5))
plt.plot(K_range, inertia, 'bo-', linewidth=2.5,
         markersize=8, markerfacecolor='red')
plt.axvline(x=2, color='green', linestyle='--',
            linewidth=2, label='Optimal K = 2')
plt.xlabel('Number of Clusters (K)', fontsize=13)
plt.ylabel('Inertia (Within-Cluster Sum of Squares)', fontsize=13)
plt.title('Elbow Method — Choosing Optimal K\nWisconsin Breast Cancer Dataset',
          fontsize=14, fontweight='bold')
plt.legend(fontsize=12)
plt.xticks(K_range)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('figure1_elbow_curve.png', dpi=300, bbox_inches='tight')
plt.close()

print("Saved: figure1_elbow_curve.png")
print()


# ------------------------------------------------------------
# 5. Run K-Means with K=2
# ------------------------------------------------------------
# random_state=42 makes the result reproducible — you'll get
# the exact same output every time you run this script.
# n_init=10 means the algorithm tries 10 random starting points
# and keeps the best result, reducing the chance of bad clusters.

print("Running K-Means with K=2...")

kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
cluster_labels = kmeans.fit_predict(X_scaled)

# K-Means doesn't know which cluster is "malignant" or "benign"
# — it just labels them 0 and 1 arbitrarily. We need to match
# these to the real labels by checking which real diagnosis
# appears most often in each cluster.
def align_labels(y_true, y_pred):
    aligned = np.zeros_like(y_pred)
    for cluster in range(2):
        mask = y_pred == cluster
        if mask.sum() > 0:
            most_common = mode(y_true[mask], keepdims=True)[0][0]
            aligned[mask] = most_common
    return aligned

labels_aligned = align_labels(y, cluster_labels)

print("Clustering complete. Cluster labels aligned to actual diagnoses.")
print()


# ------------------------------------------------------------
# 6. Calculate all performance metrics
# ------------------------------------------------------------
# For a medical screening tool, accuracy alone is misleading.
# Sensitivity is the critical metric here — it tells us what
# percentage of actual cancer cases we successfully caught.
# A high false negative rate means real cancers are being missed,
# which is the worst possible outcome in a clinical setting.

cm = confusion_matrix(y, labels_aligned)
TN = cm[0][0]   # benign correctly identified as benign
FP = cm[0][1]   # benign wrongly flagged as malignant
FN = cm[1][0]   # malignant missed — the most dangerous error
TP = cm[1][1]   # malignant correctly caught

sensitivity    = TP / (TP + FN)    # how many cancers did we catch?
specificity    = TN / (TN + FP)    # how well did we clear healthy cases?
precision      = TP / (TP + FP)    # of positive flags, how many were real?
f1_score       = 2 * (precision * sensitivity) / (precision + sensitivity)
false_neg_rate = FN / (FN + TP)    # percentage of cancers we missed
accuracy       = (TP + TN) / (TP + TN + FP + FN)
purity         = np.sum(np.amax(cm, axis=0)) / np.sum(cm)
silhouette     = silhouette_score(X_scaled, cluster_labels)

print("=" * 50)
print("RESULTS — copy these numbers into your paper")
print("=" * 50)
print()
print("Confusion Matrix breakdown:")
print(f"  True Negative  (Benign correctly cleared)  : {TN}")
print(f"  False Positive (Benign wrongly flagged)     : {FP}")
print(f"  False Negative (Cancer missed)              : {FN}  <- watch this")
print(f"  True Positive  (Cancer correctly caught)    : {TP}")
print()
print(f"  Purity Score        : {purity*100:.2f}%")
print(f"  Accuracy            : {accuracy*100:.2f}%")
print(f"  Sensitivity         : {sensitivity*100:.2f}%")
print(f"  Specificity         : {specificity*100:.2f}%")
print(f"  Precision           : {precision*100:.2f}%")
print(f"  F1 Score            : {f1_score*100:.2f}%")
print(f"  False Negative Rate : {false_neg_rate*100:.2f}%")
print(f"  Silhouette Score    : {silhouette:.4f}")
print()


# ------------------------------------------------------------
# 7. Confusion matrix heatmap — Figure 2
# ------------------------------------------------------------
# This is the most important figure in the paper. It shows
# exactly where the model succeeded and where it failed,
# in a format that both ML researchers and doctors can read.

print("Generating confusion matrix heatmap...")

plt.figure(figsize=(7, 6))
sns.heatmap(cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=['Benign', 'Malignant'],
            yticklabels=['Benign', 'Malignant'],
            linewidths=1,
            linecolor='gray',
            annot_kws={'size': 16, 'weight': 'bold'})

plt.title('Confusion Matrix — K-Means Clustering\nWisconsin Breast Cancer Dataset',
          fontsize=14, fontweight='bold', pad=15)
plt.ylabel('Actual Diagnosis', fontsize=13)
plt.xlabel('Predicted Cluster', fontsize=13)

# adding the three key metrics below the chart so readers
# don't have to hunt for them in the results table
summary = (f'Sensitivity: {sensitivity*100:.1f}%     '
           f'Specificity: {specificity*100:.1f}%     '
           f'Purity: {purity*100:.1f}%')
plt.figtext(0.5, 0.01, summary, ha='center', fontsize=11,
            style='italic',
            bbox=dict(facecolor='lightyellow', alpha=0.8))

plt.tight_layout(rect=[0, 0.06, 1, 1])
plt.savefig('figure2_confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.close()

print("Saved: figure2_confusion_matrix.png")
print()


# ------------------------------------------------------------
# 8. Cluster scatter plot — Figure 3
# ------------------------------------------------------------
# Plotting radius vs texture gives the clearest separation
# between the two clusters visually. The X markers show
# where K-Means placed its centroids after convergence.
# Even with just 2D projection you can see the clusters
# are reasonably well separated.

print("Generating cluster scatter plot...")

colors = ['#2196F3', '#F44336']      # blue = benign, red = malignant
group_labels = ['Benign', 'Malignant']

plt.figure(figsize=(10, 7))

for i, (color, label) in enumerate(zip(colors, group_labels)):
    mask = labels_aligned == i
    plt.scatter(X_scaled[mask, 0], X_scaled[mask, 1],
                c=color, label=label,
                alpha=0.55, edgecolors='white',
                linewidths=0.4, s=60)

# the black X marks are the cluster centers
plt.scatter(kmeans.cluster_centers_[:, 0],
            kmeans.cluster_centers_[:, 1],
            s=300, c='black', marker='X',
            zorder=5, label='Cluster Centroids')

plt.xlabel('Radius Mean (Normalized)', fontsize=13)
plt.ylabel('Texture Mean (Normalized)', fontsize=13)
plt.title('K-Means Clustering — Malignant vs Benign Tumors\n'
          'Wisconsin Breast Cancer Dataset (K=2)',
          fontsize=14, fontweight='bold')
plt.legend(fontsize=11)
plt.grid(True, alpha=0.2)

# purity score in the top-left corner for quick reference
plt.annotate(f'Clustering Purity: {purity*100:.1f}%',
             xy=(0.02, 0.95), xycoords='axes fraction',
             fontsize=12, fontweight='bold',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

plt.tight_layout()
plt.savefig('figure3_cluster_scatter.png', dpi=300, bbox_inches='tight')
plt.close()

print("Saved: figure3_cluster_scatter.png")
print()


# ------------------------------------------------------------
# 9. Metrics bar chart — Figure 4
# ------------------------------------------------------------
# A side-by-side view of all six metrics. Handy in the results
# section when comparing our numbers against related papers.
# The red dashed line at 90% is a commonly used threshold
# for acceptable clinical pre-screening performance.

print("Generating metrics summary bar chart...")

metric_names  = ['Purity', 'Accuracy', 'Sensitivity',
                 'Specificity', 'Precision', 'F1 Score']
metric_values = [purity, accuracy, sensitivity,
                 specificity, precision, f1_score]
bar_colors    = ['#4CAF50', '#2196F3', '#FF9800',
                 '#9C27B0', '#F44336', '#00BCD4']

plt.figure(figsize=(10, 6))
bars = plt.bar(metric_names, [v * 100 for v in metric_values],
               color=bar_colors, edgecolor='white',
               linewidth=1.2, width=0.55)

# percentage label on top of each bar
for bar, val in zip(bars, metric_values):
    plt.text(bar.get_x() + bar.get_width() / 2,
             bar.get_height() + 0.8,
             f'{val*100:.1f}%',
             ha='center', va='bottom',
             fontsize=12, fontweight='bold')

plt.ylim(0, 112)
plt.xlabel('Evaluation Metric', fontsize=13)
plt.ylabel('Score (%)', fontsize=13)
plt.title('Performance Summary — K-Means Breast Cancer Clustering\n'
          'Wisconsin Breast Cancer Dataset',
          fontsize=14, fontweight='bold')
plt.axhline(y=90, color='red', linestyle='--',
            alpha=0.5, label='90% clinical threshold')
plt.legend(fontsize=11)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('figure4_metrics_summary.png', dpi=300, bbox_inches='tight')
plt.close()

print("Saved: figure4_metrics_summary.png")
print()


# ------------------------------------------------------------
# All done — final summary
# ------------------------------------------------------------

print("=" * 50)
print("Everything generated successfully.")
print("=" * 50)
print()
print("Figures to insert into your IEEE paper:")
print("  figure1_elbow_curve.png       → Methodology section")
print("  figure2_confusion_matrix.png  → Results section")
print("  figure3_cluster_scatter.png   → Results section")
print("  figure4_metrics_summary.png   → Results section")
print()
print("Numbers to paste into your Blackbox AI prompt:")
print(f"  Purity       : {purity*100:.2f}%")
print(f"  Sensitivity  : {sensitivity*100:.2f}%")
print(f"  Specificity  : {specificity*100:.2f}%")
print(f"  F1 Score     : {f1_score*100:.2f}%")
print(f"  Silhouette   : {silhouette:.4f}")
print()
print("Next: update the numbers in the Blackbox prompt,")
print("then generate the paper section by section.")