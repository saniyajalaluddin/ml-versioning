import joblib
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LogisticRegression(max_iter=200, C=0.02)
model.fit(X_train, y_train)
acc = accuracy_score(y_test, model.predict(X_test))

joblib.dump(model, "model.joblib")
with open("metrics.txt", "w") as f:
    f.write(f"accuracy: {acc:.4f}\n")
print(f"Accuracy: {acc:.4f}")
