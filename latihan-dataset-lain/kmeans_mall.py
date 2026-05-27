import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler

# =====================================
# LOAD DATA
# =====================================
df = pd.read_csv("Mall_Customers.csv")

print(df.head())

# =====================================
# MEMILIH FITUR
# =====================================
x = df[[
    "Annual Income (k$)",
    "Spending Score (1-100)"
]]

# =====================================
# NORMALISASI
# =====================================
scaler = MinMaxScaler()

x_scaled = scaler.fit_transform(x)

# =====================================
# ELBOW METHOD
# =====================================
wcss = []

for i in range(1,11):
    kmeans = KMeans(
        n_clusters=i,
        random_state=42
    )

    kmeans.fit(x_scaled)

    wcss.append(kmeans.inertia_)

plt.figure(figsize=(7,5))

plt.plot(range(1,11), wcss, marker='o')

plt.title("Elbow Method")
plt.xlabel("Jumlah Cluster")
plt.ylabel("WCSS")

plt.savefig("elbow_method.png")
plt.show()

# =====================================
# MODEL KMEANS
# =====================================
kmeans = KMeans(
    n_clusters=5,
    random_state=42
)

y_kmeans = kmeans.fit_predict(x_scaled)

# =====================================
# VISUALISASI
# =====================================
plt.figure(figsize=(8,6))

plt.scatter(
    x_scaled[:,0],
    x_scaled[:,1],
    c=y_kmeans,
    cmap='rainbow'
)

# centroid
plt.scatter(
    kmeans.cluster_centers_[:,0],
    kmeans.cluster_centers_[:,1],
    s=200,
    c='black',
    marker='X',
    label='Centroid'
)

plt.xlabel("Annual Income")
plt.ylabel("Spending Score")

plt.title("Customer Segmentation K-Means")

plt.legend()

plt.savefig("hasil_cluster.png")
plt.show()