import numpy as np
from sklearn import datasets
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

class MyKMeans:
    def __init__(self, K=5, max_iters=100):
        self.K = K
        self.max_iters = max_iters
        # 存储聚类中心和每个点的分类标签
        self.centroids = []
        self.clusters = [[] for _ in range(self.K)]

    def fit(self, X):
        self.X = X
        n_samples, n_features = X.shape

        # 1. 初始化：从数据中随机选择 K 个点作为初始中心
        random_sample_idxs = np.random.choice(n_samples, self.K, replace=False)
        self.centroids = [self.X[idx] for idx in random_sample_idxs]

        for _ in range(self.max_iters):
            # 2. 分配步骤：将样本分配给最近的中心
            self.clusters = self._create_clusters(self.centroids)

            # 保存旧的中心点用于检查收敛
            centroids_old = self.centroids

            # 3. 更新步骤：计算新的中心点
            self.centroids = self._get_centroids(self.clusters)

            # 4. 检查是否收敛（中心点是否没变）
            if self._is_converged(centroids_old, self.centroids):
                break

    def predict(self, X):
        # 返回样本所属的簇索引
        labels = self._get_cluster_labels(self.clusters)
        return np.array(labels)

    def _create_clusters(self, centroids):
        clusters = [[] for _ in range(self.K)]
        for idx, sample in enumerate(self.X):
            centroid_idx = self._closest_centroid(sample, centroids)
            clusters[centroid_idx].append(idx)
        return clusters

    def _closest_centroid(self, sample, centroids):
        distances = [np.sqrt(np.sum((sample - point) ** 2)) for point in centroids]
        return np.argmin(distances)

    def _get_centroids(self, clusters):
        centroids = np.zeros((self.K, self.X.shape[1]))
        for cluster_idx, cluster in enumerate(clusters):
            # 取簇内所有点的均值作为新中心
            cluster_mean = np.mean(self.X[cluster], axis=0)
            centroids[cluster_idx] = cluster_mean
        return centroids

    def _is_converged(self, centroids_old, centroids_new):
        distances = [np.sqrt(np.sum((centroids_old[i] - centroids_new[i]) ** 2)) for i in range(self.K)]
        return sum(distances) == 0

    def _get_cluster_labels(self, clusters):
        # 将簇结构转换为标签数组 [0, 1, 0, 2...]
        labels = np.empty(self.X.shape[0])
        for cluster_idx, cluster in enumerate(clusters):
            for sample_idx in cluster:
                labels[sample_idx] = cluster_idx
        return labels



# --- 生成聚类数据 ---
# 生成3个簇的数据
X, y = datasets.make_blobs(n_samples=300, centers=3, n_features=2, cluster_std=1.0, random_state=42)

# --- 1. 手写模型 ---
my_kmeans = MyKMeans(K=3, max_iters=100)
my_kmeans.fit(X)
my_labels = my_kmeans.predict(X)

# --- 2. Sklearn 模型 ---
sk_kmeans = KMeans(n_clusters=3, n_init=10, random_state=42)
sk_kmeans.fit(X)
sk_labels = sk_kmeans.predict(X)

# --- 3. 结果验证 ---

print("手写 K-Means 中心点:\n", np.array(my_kmeans.centroids))
print("Sklearn K-Means 中心点:\n", sk_kmeans.cluster_centers_)

# 简单的绘图验证
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.title("My K-Means")
plt.scatter(X[:, 0], X[:, 1], c=my_labels)

plt.subplot(1, 2, 2)
plt.title("Sklearn K-Means")
plt.scatter(X[:, 0], X[:, 1], c=sk_labels)
plt.show()