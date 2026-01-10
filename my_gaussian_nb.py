import numpy as np
from sklearn.naive_bayes import GaussianNB
from sklearn import datasets
from sklearn.model_selection import train_test_split

class MyGaussianNB:
    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.classes = np.unique(y)
        n_classes = len(self.classes)

        # 初始化均值、方差和先验概率
        # 形状: [类别数, 特征数]
        self._mean = np.zeros((n_classes, n_features))
        self._var = np.zeros((n_classes, n_features))
        self._priors = np.zeros(n_classes)

        # 针对每个类别，计算其特征的均值和方差
        for idx, c in enumerate(self.classes):
            # 取出属于类别 c 的所有样本
            X_c = X[y == c]

            self._mean[idx, :] = X_c.mean(axis=0)
            self._var[idx, :] = X_c.var(axis=0)
            # 计算先验概率 P(Y) = 该类样本数 / 总样本数
            self._priors[idx] = X_c.shape[0] / float(n_samples)

    def predict(self, X):
        y_pred = [self._predict(x) for x in X]
        return np.array(y_pred)

    def _predict(self, x):
        posteriors = []

        # 计算该样本属于每一个类别的概率
        for idx, c in enumerate(self.classes):
            # 使用对数 log 防止概率过小导致下溢出 (underflow)
            # Log(P(Y) * P(X|Y)) = Log(P(Y)) + Log(P(X|Y))
            prior = np.log(self._priors[idx])
            class_conditional = np.sum(np.log(self._pdf(idx, x)))
            posterior = prior + class_conditional
            posteriors.append(posterior)

        # 返回概率最大的类别
        return self.classes[np.argmax(posteriors)]

    def _pdf(self, class_idx, x):
        # 概率密度函数 (Probability Density Function)
        mean = self._mean[class_idx]
        var = self._var[class_idx]
        numerator = np.exp(- (x - mean) ** 2 / (2 * var))
        denominator = np.sqrt(2 * np.pi * var)
        return numerator / denominator

# --- 数据 ---
X, y = datasets.make_classification(n_samples=1000, n_features=10, n_classes=2, random_state=123)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=123)

# --- 1. 手写模型 ---
my_nb = MyGaussianNB()
my_nb.fit(X_train, y_train)
my_preds = my_nb.predict(X_test)

# --- 2. Sklearn 模型 ---
sk_nb = GaussianNB()
sk_nb.fit(X_train, y_train)
sk_preds = sk_nb.predict(X_test)

# --- 3. 对比 ---
acc_my = np.mean(my_preds == y_test)
acc_sk = np.mean(sk_preds == y_test)

print(f"手写 Naive Bayes 准确率: {acc_my:.4f}")
print(f"Sklearn Naive Bayes 准确率: {acc_sk:.4f}")