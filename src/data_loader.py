from sklearn.datasets import (
    make_regression,
    load_breast_cancer,
    fetch_california_housing,
    load_diabetes,
    load_wine
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def preprocess_data(X, y, test_size=0.2, random_state=42):
    """Splits and scales the data."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, y_train, y_test

def get_synthetic_regression(n_samples=1000, n_features=10):
    """Creates synthetic regression dataset."""
    X, y, coef = make_regression(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=int(n_features/2),
        noise=10,
        coef=True,
        random_state=42
    )
    feature_names = [f"feat_{i}" for i in range(n_features)]
    X_train, X_test, y_train, y_test = preprocess_data(X, y)
    return X_train, X_test, y_train, y_test, feature_names, coef

def get_breast_cancer():
    """Classification: Breast Cancer Wisconsin."""
    data = load_breast_cancer()
    X_train, X_test, y_train, y_test = preprocess_data(data.data, data.target)
    return X_train, X_test, y_train, y_test, data.feature_names

def get_california_housing():
    """Regression: California Housing."""
    data = fetch_california_housing()
    X_train, X_test, y_train, y_test = preprocess_data(data.data, data.target)
    return X_train, X_test, y_train, y_test, data.feature_names

def get_diabetes():
    """Regression: Diabetes (Classic for Lasso)."""
    data = load_diabetes()
    X_train, X_test, y_train, y_test = preprocess_data(data.data, data.target)
    return X_train, X_test, y_train, y_test, data.feature_names

def get_wine():
    """Classification: Wine (Multi-class)."""
    data = load_wine()
    X_train, X_test, y_train, y_test = preprocess_data(data.data, data.target)
    return X_train, X_test, y_train, y_test, data.feature_names
