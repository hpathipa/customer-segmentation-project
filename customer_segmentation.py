import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Load dataset
df = pd.read_csv("data/Mall_Customers.csv")

# Display first rows
print(df.head())

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Select important columns
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

# Scale data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Elbow Method
wcss = []

for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, random_state=42)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

# Elbow Graph
plt.figure(figsize=(8,5))
plt.plot(range(1,11), wcss, marker='o')

plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")

# Save graph
plt.savefig("outputs/elbow_method.png")

plt.show()

# Apply KMeans
kmeans = KMeans(n_clusters=5, random_state=42)

clusters = kmeans.fit_predict(X_scaled)

# Add Cluster column
df['Cluster'] = clusters

# Save CSV
df.to_csv("outputs/customer_segments.csv", index=False)

# Customer Segmentation Graph
plt.figure(figsize=(10,6))

sns.scatterplot(
    x=df['Annual Income (k$)'],
    y=df['Spending Score (1-100)'],
    hue=df['Cluster'],
    palette='Set2',
    s=100
)

plt.title("Customer Segmentation")

# Save graph
plt.savefig("outputs/customer_segmentation.png")

plt.show()

print("\nCustomer Segmentation Completed Successfully")