import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load kết quả phân cụm
df = pd.read_csv("data/processed/customer_clusters_from_rules.csv")

print(df.shape)
print(df.columns)
df.head()

cluster_sizes = df["cluster"].value_counts().sort_index()
print(cluster_sizes)

cluster_sizes.plot(kind="bar")
plt.title("Quy mô các cụm khách hàng")
plt.xlabel("Cluster")
plt.ylabel("Số khách hàng")
plt.show()


rfm_cols = ["Recency", "Frequency", "Monetary"]
rfm_by_cluster = df.groupby("cluster")[rfm_cols].mean()
print(rfm_by_cluster)

rfm_by_cluster.plot(kind="bar", subplots=True, figsize=(15,4))
plt.tight_layout()
plt.show()

rule_cols = [c for c in df.columns if c.startswith("rule_")]

rules_by_cluster = df.groupby("cluster")[rule_cols].mean()
print(rules_by_cluster.head())

plt.figure(figsize=(10,6))
sns.heatmap(rules_by_cluster, cmap="Blues")
plt.title("Mức độ thỏa mãn luật kết hợp theo cụm")
plt.show()

sns.scatterplot(
    data=df,
    x="PC1",
    y="PC2",
    hue="cluster",
    palette="tab10"
)
plt.title("Trực quan hóa cụm khách hàng (PCA)")
plt.show()

rfm_by_cluster.to_csv("data/processed/rfm_by_cluster.csv")
rules_by_cluster.to_csv("data/processed/rules_by_cluster.csv")

print("Hoàn thành phân tích cho mục 2.2.7")
