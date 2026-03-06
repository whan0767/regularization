from sklearn.linear_model import (
    LinearRegression, Ridge, Lasso, ElasticNet,
    LogisticRegression
)
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, f1_score
import numpy as np

def get_regression_models(alpha=1.0, l1_ratio=0.5):
    """Returns a dictionary of regression models with specified regularization."""
    return {
        "OLS": LinearRegression(),
        "Ridge (L2)": Ridge(alpha=alpha),
        "Lasso (L1)": Lasso(alpha=alpha),
        "ElasticNet": ElasticNet(alpha=alpha, l1_ratio=l1_ratio)
    }

def get_classification_models(C=1.0, l1_ratio=0.5):
    """Returns a dictionary of classification models with specified regularization."""
    # C is the inverse of regularization strength (smaller = stronger)
    return {
        "No Regularization": LogisticRegression(penalty=None, solver='saga', max_iter=10000),
        "Ridge (L2)": LogisticRegression(penalty='l2', C=C, solver='saga', max_iter=10000),
        "Lasso (L1)": LogisticRegression(penalty='l1', C=C, solver='saga', max_iter=10000),
        "ElasticNet": LogisticRegression(penalty='elasticnet', C=C, l1_ratio=l1_ratio, solver='saga', max_iter=10000)
    }

def evaluate_regression(model, X_train, X_test, y_train, y_test):
    """Evaluates a regression model."""
    model.fit(X_train, y_train)
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    metrics = {
        "train_rmse": np.sqrt(mean_squared_error(y_train, y_train_pred)),
        "test_rmse": np.sqrt(mean_squared_error(y_test, y_test_pred)),
        "train_r2": r2_score(y_train, y_train_pred),
        "test_r2": r2_score(y_test, y_test_pred),
        "coef": getattr(model, 'coef_', None)
    }
    return metrics

def evaluate_classification(model, X_train, X_test, y_train, y_test):
    """Evaluates a classification model."""
    model.fit(X_train, y_train)
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    metrics = {
        "train_acc": accuracy_score(y_train, y_train_pred),
        "test_acc": accuracy_score(y_test, y_test_pred),
        "train_f1": f1_score(y_train, y_train_pred, average='weighted'),
        "test_f1": f1_score(y_test, y_test_pred, average='weighted'),
        "coef": getattr(model, 'coef_', None)
    }
    return metrics
