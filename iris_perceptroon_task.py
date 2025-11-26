import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

class BioPerceptron:
    def __init__(self, learning_rate=0.01, epochs=100, input_size=4):
        self.lr = learning_rate
        self.epochs = epochs
        self.w = np.random.uniform(-1, 1, size=input_size)
        self.b = np.random.uniform(-1, 1)

    def activation(self, x):
        z = np.dot(self.w, x) + self.b
        return 1 if z > 0 else 0

    def predict_score(self, x):
        return np.dot(self.w, x) + self.b

    def train(self, X, y):
        for epoch in range(self.epochs):
            error_epoch = 0
            for i in range(len(X)):
                prediction = self.activation(X[i])
                error = y[i] - prediction

                self.w += self.lr * error * X[i]
                self.b += self.lr * error
                error_epoch += error ** 2
            if epoch % 20 == 0:
                pass # print(f"Epoch {epoch}, Error: {error_epoch}")


iris = datasets.load_iris()
X = iris.data
y = iris.target
target_names = iris.target_names

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.20, random_state=42
)

models = []
for class_id in [0, 1, 2]:
    binary_y_train = np.where(y_train == class_id, 1, 0)
    p = BioPerceptron(learning_rate=0.01, epochs=100, input_size=4)
    p.train(X_train, binary_y_train)
    models.append(p)

y_pred = []
for x in X_test:
    scores = [model.predict_score(x) for model in models]
    predicted_class = np.argmax(scores)
    y_pred.append(predicted_class)

y_pred = np.array(y_pred)

accuracy = np.mean(y_pred == y_test)
print(f"Perceptron Accuracy on Test Set: {accuracy * 100:.2f}%")


pca = PCA(n_components=2)
X_test_pca = pca.fit_transform(X_test)

plt.figure(figsize=(8, 6))

colors = ['purple', 'orange', 'cyan']
markers = ['o', 'o', 'o']

for i, target_name in enumerate(target_names):
    plt.scatter(
        X_test_pca[y_pred == i, 0],
        X_test_pca[y_pred == i, 1],
        color=colors[i],
        label=f"Iris-{target_name}",
        edgecolor='k',
        s=50,
        alpha=0.9
    )

plt.title(f'Perceptron - Predictions\nAccuracy: {accuracy*100:.1f}%')
plt.xlabel('PCA 1')
plt.ylabel('PCA 2')
plt.legend(title='Predicted Class')
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig('iris_perceptron_predictions.png', dpi=300, bbox_inches='tight')
plt.show()