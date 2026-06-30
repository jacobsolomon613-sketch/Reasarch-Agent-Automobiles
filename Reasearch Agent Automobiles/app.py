import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(page_title="AI Vehicle Search Engine", layout="wide")

st.title("🚗 AI Vehicle Recommendation Engine (Hybrid Search)")

# -----------------------------
# LOAD DATA
# -----------------------------
@st.cache_data
def load_data():
    return pd.read_csv("vehicles.csv")

df = load_data()

# -----------------------------
# STYLE (OPTIONAL UI IMPROVE)
# -----------------------------
st.markdown("""
<style>
div[data-testid="stImage"] img {
    border-radius: 12px;
}
.block-container {
    padding-top: 2rem;
}
</style>
""", unsafe_allow_html=True)

# -----------------------------
# CREATE DESCRIPTION
# -----------------------------
df["description"] = df.apply(
    lambda x: f"""
    {x['name']} is a {x['type']} powered by {x['fuel']}.
    Mileage {x['mileage']} km.
    Comfort {x['comfort']}/10.
    Performance {x['performance']}/10.
    Travel {x['travel']}/10.
    """,
    axis=1
)

# -----------------------------
# LOAD MODEL
# -----------------------------
@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

model = load_model()

@st.cache_data
def get_embeddings(texts):
    return model.encode(texts)

embeddings = get_embeddings(df["description"].tolist())

# -----------------------------
# KEYWORD SCORE
# -----------------------------
def keyword_score(text, query):
    words = query.lower().split()
    text = text.lower()
    matches = sum(text.count(word) for word in words)
    return matches / len(words) if words else 0

# -----------------------------
# AI EXPLANATION
# -----------------------------
def generate_explanation(row, query):
    reasons = []

    if row["keyword_score"] > 0.6:
        reasons.append("Strong keyword match")

    if row["semantic_score"] > 0.7:
        reasons.append("Matches your intent")

    if row["performance"] >= 8:
        reasons.append("High performance")

    if row["mileage"] >= 50:
        reasons.append("Fuel efficient")

    if row["comfort"] >= 8:
        reasons.append("Very comfortable")

    return " • ".join(reasons)

# -----------------------------
# USER INPUT
# -----------------------------
st.caption("Try: 'fast bike under 2 lakh', 'comfortable scooter for daily use'")

query = st.text_input("🔍 Search your vehicle")

col1, col2 = st.columns(2)

with col1:
    vehicle_type = st.selectbox("Vehicle Type", ["All"] + list(df["type"].unique()))
    fuel = st.selectbox("Fuel Type", ["All"] + list(df["fuel"].unique()))

with col2:
    budget = st.slider("Budget", 50000, 3000000, 1000000)
    min_mileage = st.slider("Minimum Mileage", 0, 100, 20)

# -----------------------------
# SEARCH ENGINE
# -----------------------------
if st.button("Search") and query:

    temp_df = df.copy()

    # KEYWORD
    temp_df["keyword_score"] = temp_df["description"].apply(
        lambda x: keyword_score(x, query)
    )

    # SEMANTIC
    query_embedding = model.encode([query])
    semantic_scores = cosine_similarity(query_embedding, embeddings)[0]
    temp_df["semantic_score"] = semantic_scores

    # NORMALIZE
    temp_df["keyword_score"] = (
        (temp_df["keyword_score"] - temp_df["keyword_score"].min()) /
        (temp_df["keyword_score"].max() - temp_df["keyword_score"].min() + 1e-5)
    )

    temp_df["semantic_score"] = (
        (temp_df["semantic_score"] - temp_df["semantic_score"].min()) /
        (temp_df["semantic_score"].max() - temp_df["semantic_score"].min() + 1e-5)
    )

    # INTENT BOOST
    q = query.lower()
    if "fast" in q or "performance" in q:
        temp_df["semantic_score"] *= 1.2
    if "mileage" in q:
        temp_df["semantic_score"] *= 1.1
    if "comfort" in q:
        temp_df["semantic_score"] *= 1.1

    # HYBRID SCORE
    temp_df["hybrid_score"] = (
        0.5 * temp_df["semantic_score"] +
        0.3 * temp_df["keyword_score"] +
        0.2 * (temp_df["semantic_score"] * temp_df["keyword_score"])
    )

    temp_df["hybrid_score"] += temp_df["keyword_score"] * 0.2

    # FINAL NORMALIZATION
    temp_df["hybrid_score"] = (
        temp_df["hybrid_score"] - temp_df["hybrid_score"].min()
    ) / (
        temp_df["hybrid_score"].max() - temp_df["hybrid_score"].min() + 1e-5
    )

    # FILTERS
    if vehicle_type != "All":
        temp_df = temp_df[temp_df["type"] == vehicle_type]

    if fuel != "All":
        temp_df = temp_df[temp_df["fuel"] == fuel]

    temp_df = temp_df[temp_df["price_min"] <= budget]
    temp_df = temp_df[temp_df["mileage"] >= min_mileage]

    # SORT
    results = temp_df.sort_values(by="hybrid_score", ascending=False)

    # -----------------------------
    # DISPLAY (CARD UI)
    # -----------------------------
    st.subheader("🏆 Top Recommendations")

    for _, row in results.head(5).iterrows():
        st.markdown("---")

        col1, col2 = st.columns([1, 3])

        # IMAGE
        with col1:
            st.image(row["image"], width=200)

        # DETAILS
        with col2:
            st.markdown(f"### 🚗 {row['name']}")
            st.write(f"💰 ₹{row['price_min']} - ₹{row['price_max']}")
            st.write(f"⛽ {row['fuel']} | 📊 {row['mileage']} km/l")

            st.info(generate_explanation(row, query))

            score = float(row["hybrid_score"])
            safe_score = min(max(score, 0), 1)

            if score >= 0.8:
                st.success(f"⭐ {round(score,2)} Excellent Match")
            elif score >= 0.5:
                st.warning(f"⭐ {round(score,2)} Good Match")
            else:
                st.error(f"⭐ {round(score,2)} Low Match")

            # CATEGORY BARS
            st.write("Comfort")
            st.progress(row["comfort"] / 10)

            st.write("Performance")
            st.progress(row["performance"] / 10)

            st.write("Travel")
            st.progress(row["travel"] / 10)

            st.write("Overall Match")
            st.progress(safe_score)

    # -----------------------------
    # CHART
    # -----------------------------
    st.subheader("📊 Top 5 Comparison")

    top5 = results.head(5)

    fig, ax = plt.subplots()
    ax.barh(top5["name"], top5["hybrid_score"])
    ax.set_xlabel("Hybrid Score")
    ax.set_title("Top Vehicle Rankings")

    st.pyplot(fig)

    # -----------------------------
    # DEBUG TABLE
    # -----------------------------
    with st.expander("🔍 Debug Scores"):

        def color_score(val):
            if val >= 0.8:
                return "background-color: #2ecc71; color: white;"
            elif val >= 0.5:
                return "background-color: #f1c40f; color: black;"
            else:
                return "background-color: #e74c3c; color: white;"

        styled_df = results[[
            "name", "keyword_score", "semantic_score", "hybrid_score"
        ]].style.applymap(color_score, subset=["hybrid_score"])

        st.dataframe(styled_df, use_container_width=True)