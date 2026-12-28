from sklearn.datasets import load_iris
from modern_ml import evaluate_knn

def test_reproducible_held_out_evaluation():
    X, y = load_iris(return_X_y=True)
    first = evaluate_knn(X, y)
    assert first == evaluate_knn(X, y)
    assert first["k"] in (1, 3, 5)
    for metric in ("cv_accuracy", "test_accuracy", "baseline_accuracy"):
        assert 0 <= first[metric] <= 1

def test_missing_numeric_values():
    X, y = load_iris(return_X_y=True)
    X[::7, 0] = float("nan")
    assert 0 <= evaluate_knn(X, y)["test_accuracy"] <= 1
