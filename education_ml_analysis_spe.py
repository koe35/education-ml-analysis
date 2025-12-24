# Load data & preprocessing

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("special_ed_by_stage_city_ML.csv")

# Numeric columns (remove commas)
num_cols = [
    '普_分散式資源班','普_巡迴輔導班','普_集中式特教班','普_普通班接受特教服務',
    '普_小計','特_巡迴輔導班','特_集中式特教班','特_普通班接受特教服務',
    '特_小計','總計'
]

for c in num_cols:
    df[c] = df[c].astype(str).str.replace(",", "").astype(int)

# Create ratio features
ratio_base_cols = [
    '普_分散式資源班','普_巡迴輔導班','普_集中式特教班','普_普通班接受特教服務',
    '特_巡迴輔導班','特_集中式特教班','特_普通班接受特教服務'
]

for c in ratio_base_cols:
    df[c + "_ratio"] = df[c] / df['總計']

ratio_cols = [c for c in df.columns if c.endswith("_ratio")]

# Stage label mapping (Chinese → English)
stage_map = {
    "學前": "Preschool",
    "國小": "Elementary",
    "國中": "Junior High",
    "高中": "Senior High"
}

# Supervised Learning　Multiclass Classification (Education Stage)

X = df[ratio_cols]
y = df['教育階段']  # keep Chinese labels for modeling

# Standardization
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train / test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.3, random_state=42, stratify=y
)

# Logistic Regression (multinomial)
clf = LogisticRegression(max_iter=1000, multi_class="multinomial")
clf.fit(X_train, y_train)

# Prediction
y_pred = clf.predict(X_test)

# Evaluation
print("===== Logistic Regression (Multiclass) =====")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# Confusion Matrix
labels_cn = sorted(y.unique())
labels_en = [stage_map[l] for l in labels_cn]

cm = confusion_matrix(y_test, y_pred, labels=labels_cn)

plt.figure(figsize=(6, 5))
plt.imshow(cm, cmap="Blues")
plt.title("Confusion Matrix - Logistic Regression")
plt.xlabel("Predicted Stage")
plt.ylabel("Actual Stage")

plt.xticks(range(len(labels_en)), labels_en)
plt.yticks(range(len(labels_en)), labels_en)

for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, cm[i, j], ha="center", va="center", color="black")

plt.tight_layout()
plt.show()

# Unsupervised Learning　K-Means Clustering (by Education Stage)

# Average ratios for each education stage
stage_stats = df.groupby("教育階段")[ratio_cols].mean()

# K-Means (k = 2)
kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
stage_stats["cluster"] = kmeans.fit_predict(stage_stats.values)

print("\n===== K-Means Clustering Result (Education Stage) =====")
print(stage_stats)

# Scatter plot (English only)
plt.figure(figsize=(6, 6))

for stage_cn, row in stage_stats.iterrows():
    plt.scatter(
        row['普_分散式資源班_ratio'],
        row['普_巡迴輔導班_ratio'],
        s=100
    )
    plt.text(
        row['普_分散式資源班_ratio'],
        row['普_巡迴輔導班_ratio'],
        stage_map[stage_cn]
    )

plt.xlabel("Distributed Resource Room Ratio")
plt.ylabel("Itinerant Support Ratio")
plt.title("K-Means Clustering of Education Stages")
plt.grid(True)
plt.tight_layout()
plt.show()
