📊 Mall Customers Segmentation (K-Means Clustering)
📌 Overview

This project performs customer segmentation using the Mall Customers Dataset.
Using K-Means Clustering, the Elbow Method, and 3D visualization, customers are grouped based on:

Age

Annual Income

Spending Score

This helps identify purchasing behaviors and customer groups for targeted marketing strategies.

⭐ Features

Load and inspect dataset

Standardize features using StandardScaler

Identify optimal clusters using the Elbow Method

Train K-Means (k = 5)

3D visualization of customer clusters

Add cluster labels to dataset

📦 Requirements

Install required libraries:

pip install pandas numpy scikit-learn matplotlib

📁 Dataset

This project uses the file:

Mall_Customers.csv


Ensure it is present in the project directory.

🧠 Code
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Load dataset
df = pd.read_csv("Mall_Customers.csv")

print(df.head())

X = df[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ELBOW METHOD
inertia = []

for k in range(1, 11):
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    model.fit(X_scaled)
    inertia.append(model.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(range(1, 11), inertia, marker='o')
plt.title("Elbow Method")
plt.xlabel("Number of Clusters (k)")
plt.ylabel("Inertia")
plt.grid(True)
plt.show()

optimal_k = 5
model = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
df["Cluster"] = model.fit_predict(X_scaled)

print(df.head())

# 3D CLUSTER VISUALIZATION
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')

scatter = ax.scatter(
    df["Age"],
    df["Annual Income (k$)"],
    df["Spending Score (1-100)"],
    c=df["Cluster"],
    cmap="viridis",
    s=60
)

ax.set_title("3D Customer Segmentation")
ax.set_xlabel("Age")
ax.set_ylabel("Annual Income (k$)")
ax.set_zlabel("Spending Score (1-100)")

plt.colorbar(scatter)
plt.show()

📊 Output

Elbow Method Plot — determines optimal clusters

3D Segmentation Chart — visualizes customer clusters