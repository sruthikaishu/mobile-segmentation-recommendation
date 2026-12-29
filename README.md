# 📱 Mobile Product Segmentation and Recommendation System

An end-to-end ML project that segments smartphones into market tiers using K-Means clustering and recommends similar phones using cosine similarity, deployed as a Streamlit app.

## Dataset
Global Mobile Reviews Dataset: 50,000 reviews, 22 columns (7 brands, 22 models, 8 countries).

## Steps
1. **Data Loading:** CSV to pandas DataFrame
2. **Data Cleaning:** filled prices using the exchange rate, rating ↔ sentiment, source = "Unknown"; fixed data types → 49,750 rows
3. **EDA:** brand/country distribution, ratings by model, price vs rating, correlation heatmap (Plotly)
4. **Preprocessing:** feature selection, one-hot encoding, StandardScaler
5. **Clustering (K-Means):** k chosen with the Elbow method and Silhouette score
   - Product segments (22 models, price): Budget / Mid-range / Premium (silhouette 0.70)
   - User segments (reviews): Satisfied / Neutral / Dissatisfied
6. **Recommendation:** cosine similarity on price, rating and 5 spec ratings (price weighted 3×)
7. **Streamlit App:** Overview, Segments, Recommendations, Insights

## Key Insights
- Budget: Realme, Xiaomi, Motorola, OnePlus (about $516) | Mid-range: Google, Samsung (about $859) | Premium: Apple (about $1,104)
- Ratings are about 3.1 in every segment, so price does not drive satisfaction
- Overall rating is strongly linked to the spec ratings (~0.75)
- Removing brand and noisy features improved clustering from 0.235 to 0.70

## Files
- `mobile_project.ipynb`: full analysis
- `app.py`: Streamlit app
- `mobile_cleaned.csv`, `model_segments.csv`, `similarity.csv`: processed data

## How to Run
pip install -r requirements.txt
streamlit run app.py
