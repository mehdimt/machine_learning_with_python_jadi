"""Independent, reproducible examples complementing the original course."""
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score

def evaluate_knn(X, y, seed=42):
    """Select k using training folds only; evaluate once on held-out data."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=seed)
    pipeline = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             KNeighborsClassifier())
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    search = GridSearchCV(pipeline, {"kneighborsclassifier__n_neighbors": [1, 3, 5]},
                          cv=cv, scoring="accuracy", error_score="raise")
    search.fit(X_train, y_train)
    baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    return {"k": search.best_params_["kneighborsclassifier__n_neighbors"],
            "cv_accuracy": float(search.best_score_),
            "test_accuracy": float(accuracy_score(y_test, search.predict(X_test))),
            "baseline_accuracy": float(accuracy_score(y_test, baseline.predict(X_test)))}

if __name__ == "__main__":
    from sklearn.datasets import load_iris
    X, y = load_iris(return_X_y=True)
    print(evaluate_knn(X, y))
