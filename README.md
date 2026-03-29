# Breast Cancer Pre-Screening Using K-Means Clustering

## What This Project Is About

This project applies unsupervised K-Means clustering to detect
breast cancer without needing any labeled training data. The idea
came from a real problem: rural hospitals in India handle hundreds
of biopsy samples every month but have no annotated datasets to
train supervised models on. K-Means does not need labels at all,
which makes it actually deployable in those settings.

We used just three measurements from each biopsy: radius mean,
texture mean, and perimeter mean. These three can be extracted
from a basic microscope slide in under five minutes, which is
something even a technician at a Tier-3 hospital can do.

---

## Research Paper

**Title:** Unsupervised K-Means Clustering for Zero-Label Breast
Cancer Pre-Screening in Resource-Constrained Indian Healthcare
Settings

This paper was written as part of an academic research project
and targets IEEE conference submission. It honestly discusses both
the strengths and limitations of using K-Means for medical triage,
which most benchmark papers skip entirely.

---

## Results We Got

These numbers came directly from running the code on the Wisconsin
Breast Cancer Diagnostic Dataset with 569 patient records.

| Metric             | Score  |
|--------------------|--------|
| Purity Score       | 88.40% |
| Sensitivity        | 73.11% |
| Specificity        | 97.48% |
| Precision          | 94.51% |
| F1 Score           | 82.45% |
| Silhouette Score   | 0.4809 |

The high specificity of 97.48% means the model almost never
wrongly alarms a healthy patient. The sensitivity of 73.11% is a
known limitation with only three features and no supervision. We
discuss this honestly in the paper and position the tool as a
pre-screening aid rather than a final diagnosis system.

---

## How to Run It

No dataset download needed. The code pulls the dataset directly
from sklearn, so you can just install the libraries and run.

**Install dependencies:**
```
pip install pandas numpy scikit-learn matplotlib seaborn scipy
```

**Run the code:**
```
python breast_cancer_kmeans.py
```

That is it. The script will print all results to the terminal and
save four publication-ready figures in your folder automatically.

---

## Files in This Repository

```
breast_cancer_kmeans.py       The main clustering script
breast_cancer_paper.tex       Full IEEE formatted LaTeX paper
figure1_elbow_curve.png       Elbow method plot for choosing K=2
figure2_confusion_matrix.png  Confusion matrix heatmap
figure3_cluster_scatter.png   2D cluster scatter visualization
figure4_metrics_summary.png   Bar chart of all six metrics
README.md                     This file
```

---

## About the Dataset

We used the Wisconsin Breast Cancer Diagnostic Dataset, which is
one of the most well-validated benchmarks in medical machine
learning. It contains 569 patient biopsy records with 30 computed
features from cell nucleus images.

```
Source   : sklearn.datasets and UCI ML Repository
Samples  : 569 total
Benign   : 357 cases (62.7%)
Malignant: 212 cases (37.3%)
Features : Radius Mean, Texture Mean, Perimeter Mean
```

---

## Author
Gayathri Karanam,
Department of Electronics and Computer Engineering,
Vignan's Institute of Information Technology, Vishakapatnam, India
