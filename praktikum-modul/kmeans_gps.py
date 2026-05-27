import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler

# ==========================================
# LOAD DATA
# ==========================================
baca = pd.read_csv("go_track_tracks.csv")

print("5 Data Pertama")
print(baca.head())

print("\nInfo Dataset")
print(baca.info())

# ==========================================
# MENGHAPUS KOLOM YANG TIDAK DIPERLUKAN
# ==========================================
baca = baca.drop(["linha"], axis=1)

# ==========================================
# MEMILIH FITUR
# ==========================================
baca_x = baca.iloc[:, 1:3]

print("\nData Fitur")
print(baca_x.head())

# ==========================================
# VISUALISASI DATA AWAL
# ==========================================
plt.figure(figsize=(7,5))

plt.scatter(
    baca["distance"],
    baca["speed"],
    s=10,
    c="red",
    alpha=0.5
)

plt.xlabel("Distance")
plt.ylabel("Speed")
plt.title("Sebaran Data Awal")

plt.savefig("sebaran_data_awal.png")
plt.show()

# ==========================================
# UBAH DATAFRAME MENJADI ARRAY
# ==========================================
x_array = np.array(baca_x)

print("\nArray Data")
print(x_array)

# ==========================================
# NORMALISASI DATA
# ==========================================
scaler = MinMaxScaler()

x_scaled = scaler.fit_transform(x_array)

print("\nData Setelah Normalisasi")
print(x_scaled)

# ==========================================
# MEMBUAT MODEL KMEANS
# ==========================================
kmeans = KMeans(
    n_clusters=3,
    random_state=42
)

kmeans.fit(x_scaled)

# ==========================================
# HASIL CLUSTER
# ==========================================
print("\nLabel Cluster")
print(kmeans.labels_)

# Tambahkan ke dataframe
baca["kluster"] = kmeans.labels_

print("\nData Dengan Cluster")
print(baca.head())

# ==========================================
# VISUALISASI HASIL CLUSTER
# ==========================================
plt.figure(figsize=(8,6))

plt.scatter(
    x_scaled[:,0],
    x_scaled[:,1],
    c=baca["kluster"],
    cmap="viridis"
)

# centroid
plt.scatter(
    kmeans.cluster_centers_[:,0],
    kmeans.cluster_centers_[:,1],
    s=200,
    c="red",
    marker="X",
    label="Centroid"
)

plt.xlabel("Distance")
plt.ylabel("Speed")
plt.title("Hasil K-Means Clustering")

plt.legend()

plt.savefig("hasil_cluster.png")
plt.show()