import streamlit as st
import pandas as pd
import plotly.express as px

# Page setup (must be the first Streamlit command)
st.set_page_config(page_title="Mobile Segmentation & Recommendation", page_icon="📱", layout="wide")

st.title("📱 Mobile Segmentation & Recommendation")
st.caption("Global Mobile Reviews Dataset | K-Means Clustering + Cosine Similarity")

# Load the files saved from the notebook
model_df = pd.read_csv("model_segments.csv", index_col=0)
sim_df = pd.read_csv("similarity.csv", index_col=0)

segment_order = ["Budget", "Mid-range", "Premium"]

# Recommendation function (same as the notebook)
def recommend(model_name, n=3):
    return sim_df[model_name].sort_values(ascending=False).iloc[1:n + 1]

tab1, tab2, tab3, tab4 = st.tabs(["📊 Overview", "🎯 Segments", "📱 Recommendations", "💡 Insights"])

# ---------------- TAB 1: OVERVIEW ----------------
with tab1:
    st.header("Dataset Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Phone Models", len(model_df))
    c2.metric("Average Price", f"${model_df['price_usd'].mean():.0f}")
    c3.metric("Average Rating", f"{model_df['rating'].mean():.2f}")
    c4.metric("Segments", model_df["segment"].nunique())

    st.write("Cleaned data: 49,750 reviews (from 50,000) across 7 brands and 8 countries, averaged into 22 phone models.")
    st.subheader("Model-level Data")
    st.dataframe(model_df.round(2), use_container_width=True)

# ---------------- TAB 2: SEGMENTS ----------------
with tab2:
    st.header("Product Segmentation (K-Means, k=3)")
    st.write("Clustered the 22 models on **price**. Silhouette score = **0.70** (strong separation).")

    summary = (model_df.groupby("segment")
               .agg(models=("price_usd", "count"),
                    avg_price=("price_usd", "mean"),
                    avg_rating=("rating", "mean"))
               .reindex(segment_order).round(2).reset_index())
    st.dataframe(summary, use_container_width=True)

    plot_df = model_df.reset_index()
    fig = px.scatter(plot_df, x="price_usd", y="rating", color="segment",
                     hover_name="model", category_orders={"segment": segment_order},
                     title="Product Segments by Price",
                     labels={"price_usd": "Average Price (USD)", "rating": "Average Rating"})
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Explore a Segment")
    chosen = st.selectbox("Select a segment", segment_order)
    seg_phones = model_df[model_df["segment"] == chosen][["price_usd", "rating"]]
    st.dataframe(seg_phones.sort_values("price_usd").round(2), use_container_width=True)

    st.subheader("User Segmentation (review level)")
    st.write("Clustering all 49,750 reviews gave groups with the **same price (~$690)** but different ratings, so these are customer satisfaction segments.")
    user_seg = pd.DataFrame({
        "Segment": ["Satisfied", "Neutral", "Dissatisfied"],
        "Reviews": [14024, 18044, 17682],
        "Avg Price ($)": [689.95, 688.52, 690.49],
        "Avg Rating": [4.49, 3.38, 1.75],
    })
    st.dataframe(user_seg, use_container_width=True, hide_index=True)

# ---------------- TAB 3: RECOMMENDATIONS ----------------
with tab3:
    st.header("Find Similar Phones")
    st.write("Cosine similarity on price, rating and 5 spec ratings (price weighted 3×).")

    phone = st.selectbox("Choose a phone", sorted(sim_df.index))
    info = model_df.loc[phone]
    st.info(f"**{phone}** | ${info['price_usd']:.0f} | Rating {info['rating']:.2f} | {info['segment']}")

    recs = recommend(phone)
    rec_df = model_df.loc[recs.index, ["price_usd", "rating", "segment"]].copy()
    rec_df["similarity"] = recs.values
    st.subheader("Top 3 Recommendations")
    st.dataframe(rec_df.round(3), use_container_width=True)

    fig2 = px.bar(rec_df.reset_index(), x="model", y="similarity", color="segment",
                  category_orders={"segment": segment_order},
                  title=f"Most Similar to {phone}",
                  labels={"model": "Phone", "similarity": "Similarity Score"})
    st.plotly_chart(fig2, use_container_width=True)

# ---------------- TAB 4: INSIGHTS ----------------
with tab4:
    st.header("💡 Key Insights")

    # Quick takeaways row
    k1, k2, k3 = st.columns(3)
    k1.metric("Price Tiers Found", "3", "Budget / Mid / Premium")
    k2.metric("Best Silhouette", "0.70", "+0.465 vs all features")
    k3.metric("Avg Rating (all tiers)", "≈ 3.1", "same everywhere", delta_color="off")

    with st.expander("💰 Which brands sit in which price tier?", expanded=True):
        brand_tier = model_df.reset_index()
        fig_t = px.strip(brand_tier, x="price_usd", y="segment", hover_name="model",
                         category_orders={"segment": segment_order},
                         labels={"price_usd": "Average Price (USD)", "segment": ""})
        st.plotly_chart(fig_t, use_container_width=True)
        st.write("Budget: Realme, Xiaomi, Motorola, OnePlus. Mid-range: Google, Samsung. Premium: Apple.")

    with st.expander("⭐ Do expensive phones get better ratings?"):
        avg = model_df.groupby("segment")["rating"].mean().reindex(segment_order).reset_index()
        fig_r = px.bar(avg, x="segment", y="rating", text_auto=".2f",
                       labels={"segment": "Segment", "rating": "Average Rating"})
        fig_r.update_yaxes(range=[0, 5])
        st.plotly_chart(fig_r, use_container_width=True)
        st.write("No. On a 1–5 scale, every tier is rated about 3.1.")

    with st.expander("😊 How satisfied are customers?"):
        users = pd.DataFrame({"Group": ["Satisfied", "Neutral", "Dissatisfied"],
                              "Reviews": [14024, 18044, 17682]})
        fig_u = px.pie(users, names="Group", values="Reviews", hole=0.5)
        st.plotly_chart(fig_u, use_container_width=True)
        st.write("About 1 in 3 reviews is dissatisfied, at every price level (~$690 average in each group).")

    with st.expander("🔧 What made the clustering better?"):
        steps = pd.DataFrame({"Attempt": ["All features", "Price + rating", "Price only"],
                              "Silhouette": [0.235, 0.43, 0.70]})
        fig_s = px.line(steps, x="Attempt", y="Silhouette", markers=True, text="Silhouette")
        fig_s.update_traces(textposition="top center")
        st.plotly_chart(fig_s, use_container_width=True)
        st.write("Removing noisy features step by step gave much clearer segments.")

    with st.expander("📱 How do the recommendations work?"):
        st.write("Cosine similarity on price, rating and 5 spec ratings, with price weighted 3×. "
                 "So suggestions stay in a similar price range, and the specs act as tie-breakers.")