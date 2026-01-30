from __future__ import annotations

from collections import defaultdict
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeRegressor
from tqdm import tqdm

from typing import Optional


def score(clf, x, y):
    return roc_auc_score(y == 1, clf.predict_proba(x)[:, 1])


class Boosting:

    def __init__(
        self,
        base_model_class=DecisionTreeRegressor,
        base_model_params: Optional[dict] = None,
        n_estimators: int = 10,
        learning_rate: float = 0.1,
        subsample: float = 1.0,
        early_stopping_rounds: Optional[int] = None,
        verbose: bool = False,
        random_state: Optional[int] = None,
    ):
        self.base_model_class = base_model_class
        self.base_model_params: dict = {} if base_model_params is None else base_model_params
        
        if random_state is not None:
            self.base_model_params['random_state'] = random_state

        self.n_estimators: int = n_estimators
        self.learning_rate: float = learning_rate
        self.subsample: float = subsample
        self.early_stopping_rounds: Optional[int] = early_stopping_rounds
        self.verbose: bool = verbose
        self.random_state: Optional[int] = random_state

        self.models: list = []
        self.gammas: list = []

        self.history = defaultdict(list)  
        self.sigmoid = lambda x: 1 / (1 + np.exp(-x))
        self.loss_fn = lambda y, z: -np.log(self.sigmoid(y * z)).mean()
        self.loss_derivative = lambda y, z: -y * (1 - self.sigmoid(y * z))

    def partial_fit(self, X, y, predictions):
        """
        Обучает одну базовую модель и обновляет предсказания
        """
        residuals = -self.loss_derivative(y, predictions)
        model = self.base_model_class(**self.base_model_params)
        if self.subsample < 1.0:
            n_samples = X.shape[0]
            indices = np.random.choice(n_samples, size=int(n_samples * self.subsample), replace=False)
            X_sub = X[indices]
            residuals_sub = residuals[indices]
        else:
            X_sub = X
            residuals_sub = residuals
        
        model.fit(X_sub, residuals_sub)
        new_predictions = model.predict(X)
        gamma = self.find_optimal_gamma(y, predictions, new_predictions)
        updated_predictions = predictions + self.learning_rate * gamma * new_predictions
        
        return model, gamma, updated_predictions

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        """
        :param X_train: features array (train set)
        :param y_train: targets array (train set), предполагается y ∈ {-1, 1}
        :param X_val: features array (eval set)
        :param y_val: targets array (eval set)
        """
        if set(np.unique(y_train)) == {0, 1}:
            y_train = 2 * y_train - 1  
        
        train_predictions = np.zeros(y_train.shape[0])
        iterator = range(self.n_estimators)
        if self.verbose:
            iterator = tqdm(iterator, desc="Training Boosting")
        
        best_score = -np.inf
        no_improve_count = 0
        
        for i in iterator:
            model, gamma, train_predictions = self.partial_fit(
                X_train, y_train, train_predictions
            )
            
            self.models.append(model)
            self.gammas.append(gamma)
            train_loss = self.loss_fn(y_train, train_predictions)
            self.history["train_loss"].append(train_loss)
            train_proba = self.sigmoid(train_predictions)
            train_roc_auc = roc_auc_score((y_train + 1) // 2, train_proba)
            self.history["train_roc_auc"].append(train_roc_auc)

            if X_val is not None and y_val is not None:
                if set(np.unique(y_val)) == {0, 1}:
                    y_val_transformed = 2 * y_val - 1
                else:
                    y_val_transformed = y_val
                
                val_predictions = self._predict_raw(X_val)
                val_loss = self.loss_fn(y_val_transformed, val_predictions)
                self.history["val_loss"].append(val_loss)
                
                val_proba = self.sigmoid(val_predictions)
                val_roc_auc = roc_auc_score(y_val, val_proba)
                self.history["val_roc_auc"].append(val_roc_auc)
                
                if self.early_stopping_rounds is not None:
                    if val_roc_auc > best_score:
                        best_score = val_roc_auc
                        no_improve_count = 0
                    else:
                        no_improve_count += 1
                    
                    if no_improve_count >= self.early_stopping_rounds:
                        if self.verbose:
                            print(f"Early stopping at iteration {i}")
                        break

    def _predict_raw(self, X):
        """Предсказывает сырые значения (до сигмоиды)"""
        predictions = np.zeros(X.shape[0])
        for model, gamma in zip(self.models, self.gammas):
            predictions += self.learning_rate * gamma * model.predict(X)
        return predictions

    def predict_proba(self, X):
        """Предсказывает вероятности класса 1"""
        raw_predictions = self._predict_raw(X)
        proba = self.sigmoid(raw_predictions)
        return np.vstack([1 - proba, proba]).T

    def predict(self, X, threshold=0.5):
        """Предсказывает метки классов"""
        proba = self.predict_proba(X)[:, 1]
        return (proba >= threshold).astype(int)

    def find_optimal_gamma(self, y, old_predictions, new_predictions) -> float:
        """Находит оптимальный шаг линииного поиска"""
        gammas = np.linspace(start=0, stop=1, num=100)
        losses = [self.loss_fn(y, old_predictions + gamma * new_predictions) 
                 for gamma in gammas]
        return gammas[np.argmin(losses)]

    def score(self, X, y):
        return score(self, X, y)
        
    def plot_history(self, X=None, y=None):
        """
        Строит графики истории обучения
        :param X: features array (any set)
        :param y: targets array (any set)
        """
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        ax = axes[0]
        ax.plot(self.history["train_loss"], label="Train Loss")
        if "val_loss" in self.history:
            ax.plot(self.history["val_loss"], label="Val Loss")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Loss")
        ax.set_title("Loss History")
        ax.legend()
        ax.grid(True)
        
        ax = axes[1]
        ax.plot(self.history["train_roc_auc"], label="Train ROC-AUC")
        if "val_roc_auc" in self.history:
            ax.plot(self.history["val_roc_auc"], label="Val ROC-AUC")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("ROC-AUC")
        ax.set_title("ROC-AUC History")
        ax.legend()
        ax.grid(True)
        
        plt.tight_layout()
        plt.show()