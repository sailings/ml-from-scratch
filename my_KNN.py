from collections import Counter
import numpy as np
from sklearn import datasets
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split

class MyKNN:
    def __init__(self, k=3):
        self.k = k

    def fit(self, X, y):
        # kNN 实际上不需要训练，只需要把数据存起来
        self.X_train = X
        self.y_train = y

    def predict(self, X):
        predicted_labels = [self._predict(x) for x in X]
        return np.array(predicted_labels)

    def _predict(self, x):
        # 1. 计算新点 x 与所有训练点之间的距离 (欧氏距离)
        distances = [np.sqrt(np.sum((x_train - x) ** 2)) for x_train in self.X_train]

        # 2. 获取最近的 k 个邻居的索引
        # argsort 返回的是排序后的索引
        k_indices = np.argsort(distances)[:self.k]

        # 3. 获取这 k 个邻居的标签
        k_nearest_labels = [self.y_train[i] for i in k_indices]

        # 4. 投票：出现次数最多的标签即为预测结果
        most_common = Counter(k_nearest_labels).most_common(1)
        return most_common[0][0]

# --- 加载数据 ---
iris = datasets.load_iris()
X, y = iris.data, iris.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1234)

# --- 1. 手写模型 ---
my_knn = MyKNN(k=3)
my_knn.fit(X_train, y_train)
my_preds = my_knn.predict(X_test)

# --- 2. Sklearn 模型 ---
sk_knn = KNeighborsClassifier(n_neighbors=3)
sk_knn.fit(X_train, y_train)
sk_preds = sk_knn.predict(X_test)

# --- 3. 准确率对比 ---
acc_my = np.sum(my_preds == y_test) / len(y_test)
acc_sk = np.sum(sk_preds == y_test) / len(y_test)

print(f"手写 kNN 准确率: {acc_my:.4f}")
print(f"Sklearn kNN 准确率: {acc_sk:.4f}")
