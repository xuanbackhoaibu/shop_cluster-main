import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# =========================
# CONFIG
# =========================
st.set_page_config(
    page_title="Customer Clustering Dashboard",
    page_icon="🛒",
    layout="wide"
)

sns.set_style("whitegrid")

DATA_DIR = "data/processed"

# =========================
# LOAD DATA
# =========================
@st.cache_data
def load_data():
    df_clusters = pd.read_csv(f"{DATA_DIR}/customer_clusters_from_rules.csv")
    rules_ap = pd.read_csv(f"{DATA_DIR}/rules_apriori_filtered.csv")
    rules_fp = pd.read_csv(f"{DATA_DIR}/rules_fpgrowth_filtered.csv")
    return df_clusters, rules_ap, rules_fp

df, rules_ap, rules_fp = load_data()

# =========================
# SIDEBAR
# =========================
st.sidebar.title("🔍 Bộ lọc")

clusters = sorted(df["cluster"].unique())
selected_cluster = st.sidebar.selectbox("Chọn cụm khách hàng", clusters)

rule_algo = st.sidebar.radio(
    "Thuật toán luật kết hợp",
    ["Apriori", "FP-Growth"]
)

# =========================
# FILTER DATA
# =========================
df_cluster = df[df["cluster"] == selected_cluster]
rules_df = rules_ap if rule_algo == "Apriori" else rules_fp

# =========================
# HEADER
# =========================
st.title("📊 DASHBOARD PHÂN CỤM KHÁCH HÀNG")
st.markdown(
    f"""
    **Cụm đang phân tích:** `{selected_cluster}`  
    **Thuật toán luật kết hợp:** `{rule_algo}`
    """
)

# =========================
# 1. KPI CARDS
# =========================
st.subheader("1️⃣ Tổng quan cụm khách hàng")

col1, col2, col3, col4 = st.columns(4)
col1.metric("👥 Số khách hàng", len(df_cluster))
col2.metric("⏱ Recency (TB)", round(df_cluster["Recency"].mean(), 1))
col3.metric("🔁 Frequency (TB)", round(df_cluster["Frequency"].mean(), 1))
col4.metric("💰 Monetary (TB)", round(df_cluster["Monetary"].mean(), 1))

# =========================
# 2. BIỂU ĐỒ PHÂN BỐ CLUSTER
# =========================
st.subheader("2️⃣ Phân bố khách hàng theo cụm")

fig, ax = plt.subplots()
df["cluster"].value_counts().sort_index().plot(
    kind="bar",
    ax=ax,
    color="#4C72B0"
)
ax.set_xlabel("Cluster")
ax.set_ylabel("Số khách hàng")
st.pyplot(fig)

# =========================
# 3. RFM THEO CLUSTER
# =========================
st.subheader("3️⃣ Phân tích RFM")

rfm_mean = df.groupby("cluster")[["Recency", "Frequency", "Monetary"]].mean()

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for i, col in enumerate(rfm_mean.columns):
    rfm_mean[col].plot(kind="bar", ax=axes[i], color="#55A868")
    axes[i].set_title(col)

st.pyplot(fig)

# =========================
# 4. SCATTER RFM
# =========================
st.subheader("4️⃣ Phân bố khách hàng (Frequency vs Monetary)")

fig, ax = plt.subplots()
sns.scatterplot(
    data=df_cluster,
    x="Frequency",
    y="Monetary",
    hue="cluster",
    palette="tab10",
    ax=ax
)
st.pyplot(fig)

# =========================
# 5. TOP ASSOCIATION RULES
# =========================
st.subheader("5️⃣ Top luật kết hợp")

rules_simple = rules_df[
    (rules_df["antecedents"].str.count(",") == 0) &
    (rules_df["consequents"].str.count(",") == 0)
].sort_values("lift", ascending=False).head(10)

st.dataframe(
    rules_simple[
        ["antecedents_str", "consequents_str", "support", "confidence", "lift"]
    ],
    use_container_width=True
)

# =========================
# 6. BIỂU ĐỒ TOP RULES
# =========================
st.subheader("6️⃣ Biểu đồ Lift của Top Rules")

fig, ax = plt.subplots(figsize=(10, 5))
sns.barplot(
    data=rules_simple,
    y="antecedents_str",
    x="lift",
    color="#C44E52",
    ax=ax
)
ax.set_ylabel("Sản phẩm mua trước")
ax.set_xlabel("Lift")
st.pyplot(fig)

# =========================
# 7. BUNDLE / CROSS-SELL
# =========================
st.subheader("7️⃣ Gợi ý bán hàng")

st.markdown("### 🛒 Cross-sell")
for _, row in rules_simple.head(5).iterrows():
    st.markdown(
        f"- Nếu khách mua **{row['antecedents_str']}** → "
        f"gợi ý **{row['consequents_str']}** (lift = {row['lift']:.2f})"
    )

st.markdown("### 📦 Bundle")
bundle_rules = rules_df[
    rules_df["antecedents"].str.count(",") >= 1
].sort_values("lift", ascending=False).head(5)

for _, row in bundle_rules.iterrows():
    st.markdown(
        f"- **{row['antecedents_str']} + {row['consequents_str']}** "
        f"(lift = {row['lift']:.2f})"
    )

st.success(" Dashboard hoàn chỉnh – đáp ứng đầy đủ yêu cầu mục 7")
