import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.model_selection import cross_val_score
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

st.set_page_config(page_title="Clustering App", layout="wide")
st.title("🍷 Wine Clustering Streamlit App")

# -------------------------------
# LOAD DATASET
# -------------------------------
wine = load_wine()
df = pd.DataFrame(wine.data, columns=wine.feature_names)

# -------------------------------
# SCALING
# -------------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df)

# -------------------------------
# CLUSTERING
# -------------------------------
k = st.slider("Select Number of Clusters", 2, 6, 3)

kmeans = KMeans(n_clusters=k, random_state=42)
clusters = kmeans.fit_predict(X_scaled)

df["Cluster"] = clusters

# -------------------------------
# CROSS VALIDATION
# -------------------------------
cv_scores = cross_val_score(kmeans, X_scaled, clusters, cv=5)

st.subheader("📈 Cross Validation Score")
st.write(f"Average CV Score: **{cv_scores.mean():.4f}**")

# -------------------------------
# PCA VISUALIZATION
# -------------------------------
pca = PCA(n_components=2)
pca_data = pca.fit_transform(X_scaled)

# plt.figure()
# plt.scatter(pca_data[:, 0], pca_data[:, 1], c=clusters)
# plt.xlabel("PCA 1")
# plt.ylabel("PCA 2")
# plt.title("Cluster Visualization")
# st.pyplot(plt)

# -------------------------------
# SAVE MODEL & SCALER
# -------------------------------
if st.button("💾 Save Model"):
    joblib.dump(scaler, "scaler.pkl")
    joblib.dump(kmeans, "kmeans_model.pkl")
    st.success("✅ Model & Scaler Saved Successfully!")

# -------------------------------
# PREDICTION
# -------------------------------
st.subheader("🔮 Predict Cluster")

input_data = []
for col in wine.feature_names:
    value = st.number_input(
        f"{col}",
        float(df[col].min()),
        float(df[col].max())
    )
    input_data.append(value)

if st.button("Predict Cluster"):
    if os.path.exists("scaler.pkl") and os.path.exists("kmeans_model.pkl"):
        scaler = joblib.load("scaler.pkl")
        model = joblib.load("kmeans_model.pkl")

        input_scaled = scaler.transform([input_data])
        prediction = model.predict(input_scaled)

        st.success(f"Predicted Cluster: **{prediction[0]}**")
    else:
        st.error("❌ Model not found. Please save the model first.")
