from sklearn.linear_model import LogisticRegression
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn import datasets

class MyLogisticRegression:
    def __init__(self, learning_rate=0.001, n_iterations=1000):
        self.lr = learning_rate
        self.n_iterations = n_iterations
        self.weights = None
        self.bias = None

    # Sigmoid 函数：将任意实数映射到 (0, 1)
    def _sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0

        for _ in range(self.n_iterations):
            # 1. 线性预测
            linear_model = np.dot(X, self.weights) + self.bias
            # 2. 概率预测
            y_predicted = self._sigmoid(linear_model)

            # 3. 计算梯度 (逻辑回归的梯度公式推导后与线性回归惊人地相似)
            dw = (1 / n_samples) * np.dot(X.T, (y_predicted - y))
            db = (1 / n_samples) * np.sum(y_predicted - y)

            # 4. 更新参数
            self.weights -= self.lr * dw
            self.bias -= self.lr * db

    def predict(self, X):
        linear_model = np.dot(X, self.weights) + self.bias
        y_predicted = self._sigmoid(linear_model)
        # 如果概率大于 0.5 预测为 1，否则为 0
        y_predicted_cls = [1 if i > 0.5 else 0 for i in y_predicted]
        return np.array(y_predicted_cls)

# --- 生成二分类数据 ---
# 乳腺癌数据集是经典的二分类数据
bc = datasets.load_breast_cancer()
X, y = bc.data, bc.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1234)

# --- 1. 手写模型 ---
my_lr = MyLogisticRegression(learning_rate=0.0001, n_iterations=1000)
my_lr.fit(X_train, y_train)
my_preds = my_lr.predict(X_test)

# --- 2. Sklearn 模型 ---
# max_iter 设置大一点以保证收敛
sk_lr = LogisticRegression(max_iter=1000)
sk_lr.fit(X_train, y_train)
sk_preds = sk_lr.predict(X_test)

# --- 3. 结果对比 ---
def accuracy(y_true, y_pred):
    return np.sum(y_true == y_pred) / len(y_true)

print(f"手写 LogReg 准确率: {accuracy(y_test, my_preds):.4f}")
print(f"Sklearn LogReg 准确率: {accuracy(y_test, sk_preds):.4f}")
