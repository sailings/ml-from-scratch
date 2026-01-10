import numpy as np
from sklearn.model_selection import train_test_split
from sklearn import datasets
from sklearn.linear_model import LinearRegression # 官方库
import matplotlib.pyplot as plt

class MyLinearRegression:
    def __init__(self, learning_rate=0.01, n_iterations=1000):
        self.lr = learning_rate
        self.n_iterations = n_iterations
        self.weights = None
        self.bias = None

    def fit(self, X, y):
        # 初始化参数
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0

        # 梯度下降迭代
        for _ in range(self.n_iterations):
            # 1. 前向传播：计算预测值 y_pred = wx + b
            y_predicted = np.dot(X, self.weights) + self.bias

            # 2. 计算梯度（导数）
            # dw = (2/N) * sum(x * (y_pred - y))
            dw = (1 / n_samples) * np.dot(X.T, (y_predicted - y))
            # db = (2/N) * sum(y_pred - y)
            db = (1 / n_samples) * np.sum(y_predicted - y)

            # 3. 更新参数：向梯度的反方向移动
            self.weights -= self.lr * dw
            self.bias -= self.lr * db

    def predict(self, X):
        return np.dot(X, self.weights) + self.bias


# --- 生成数据 ---
X, y = datasets.make_regression(n_samples=1000, n_features=1, noise=10, random_state=4)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1234)

# --- 1. 使用我们需要手写的模型 ---
my_model = MyLinearRegression(learning_rate=0.01, n_iterations=1000)
my_model.fit(X_train, y_train)
my_predictions = my_model.predict(X_test)

# --- 2. 使用 Sklearn 对比 ---
sk_model = LinearRegression()
sk_model.fit(X_train, y_train)
sk_predictions = sk_model.predict(X_test)

# --- 3. 结果对比 ---
# 均方误差 (MSE)
def mse(y_true, y_pred):
    return np.mean((y_true - y_pred)**2)

print(f"手写模型 MSE: {mse(y_test, my_predictions):.4f}")
print(f"Sklearn模型 MSE: {mse(y_test, sk_predictions):.4f}")
print("-" * 30)
print(f"手写权重: {my_model.weights[0]:.4f}, 偏置: {my_model.bias:.4f}")
print(f"Sklearn权重: {sk_model.coef_[0]:.4f}, 偏置: {sk_model.intercept_:.4f}")

plt.scatter(X_test, y_test, color='black')
plt.plot(X_test, my_predictions, color='blue', linewidth=3)
plt.show()