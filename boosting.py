from __future__ import annotations

from collections import defaultdict
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeRegressor
from tqdm import tqdm
from typing import Optional, Tuple, Iterable, Dict, Any


def score(clf, x, y):
    return roc_auc_score(y == 1, clf.predict_proba(x)[:, 1])


class CatEncoder:
    """
    Вспомогательный класс для target encoding категориальных признаков
    """
    def __init__(self, weight: float = 10.0):
        self.weight = weight
        self.encodings: Dict[int, Dict[Any, float]] = {}
        self.global_means: Dict[int, float] = {}
        self.prior = None
        
    def fit(self, X: np.ndarray, y: np.ndarray, cat_features: Iterable):
        self.prior = np.mean(y)
        
        for col_idx in cat_features:
            categories = X[:, col_idx]
            categories_str = categories.astype(str)
            unique_cats = np.unique(categories_str)
            cat_stats = {}
            
            for cat in unique_cats:
                mask = categories_str == cat
                cat_count = np.sum(mask)
                cat_sum = np.sum(y[mask])
                
                cat_mean = (cat_sum + self.weight * self.prior) / (cat_count + self.weight)
                cat_stats[cat] = cat_mean
            
            self.encodings[col_idx] = cat_stats
            self.global_means[col_idx] = np.mean(list(cat_stats.values()))
        
        return self
    
    def transform(self, X: np.ndarray, cat_features: Iterable) -> np.ndarray:
        X_transformed = X.copy()
        
        for col_idx in cat_features:
            if col_idx not in self.encodings:
                continue
                
            categories = X[:, col_idx]
            categories_str = categories.astype(str)
            encoded_col = np.zeros(len(categories))
            cat_stats = self.encodings[col_idx]
            
            for i, cat in enumerate(categories_str):
                if cat in cat_stats:
                    encoded_col[i] = cat_stats[cat]
                else:
                    encoded_col[i] = self.global_means[col_idx]

            if X_transformed.dtype != float and X_transformed.dtype != np.float64:
                X_new = np.zeros(X_transformed.shape, dtype=float)
                for j in range(X_transformed.shape[1]):
                    if j in cat_features:
                        if j == col_idx:
                            X_new[:, j] = encoded_col
                        else:
                            X_new[:, j] = X_transformed[:, j].astype(float)
                    else:
                        X_new[:, j] = X_transformed[:, j].astype(float)
                X_transformed = X_new
            else:
                X_transformed[:, col_idx] = encoded_col
        
        return X_transformed


class Boosting:

    def __init__(
        self,
        base_model_class=DecisionTreeRegressor,
        base_model_params: Optional[dict] = None,
        n_estimators: int = 10,
        learning_rate: float = 0.1,
        subsample: float = 1.0,
        early_stopping_rounds: int = 0,
        eval_metric: Optional[str] = None,
        verbose: bool = False,
        random_state: Optional[int] = None,
        cat_features: Optional[Iterable] = None,
        cat_weight: float = 10.0,
    ):
        self.base_model_class = base_model_class
        self.base_model_params: dict = {} if base_model_params is None else base_model_params
        
        if random_state is not None:
            self.base_model_params['random_state'] = random_state

        self.n_estimators: int = n_estimators
        self.learning_rate: float = learning_rate
        self.subsample: float = subsample
        self.early_stopping_rounds: int = early_stopping_rounds
        self.eval_metric: str = eval_metric if eval_metric else 'roc_auc'
        self.verbose: bool = verbose
        self.random_state: Optional[int] = random_state
        self.cat_features = list(cat_features) if cat_features is not None else []
        self.cat_weight = cat_weight
        self.cat_encoder = None  

        self.models: list = []
        self.gammas: list = []
        self.history = defaultdict(list)

        self.sigmoid = lambda x: 1 / (1 + np.exp(-x))
        self.loss_fn = lambda y, z: -np.log(self.sigmoid(y * z)).mean()
        self.loss_derivative = lambda y, z: -y * (1 - self.sigmoid(y * z))

    def _cat_fit(self, X: np.ndarray, y: np.ndarray):
        """Внутренний метод для построения счетчиков категориальных признаков"""
        if self.cat_features:
            self.cat_encoder = CatEncoder(weight=self.cat_weight)
            self.cat_encoder.fit(X, y, self.cat_features)
    
    def _cat_transform(self, X: np.ndarray) -> np.ndarray:
        """Внутренний метод для применения счетчиков"""
        if self.cat_encoder is not None and self.cat_features:
            return self.cat_encoder.transform(X, self.cat_features)
        return X

    def partial_fit(self, X, y, predictions):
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

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, 
            eval_set: Tuple[np.ndarray] | None = None, 
            use_best_model: bool = False):
        
        if self.cat_features:
            if self.verbose:
                print(f"Applying target encoding to categorical features: {self.cat_features}")
            self._cat_fit(X_train, y_train)
            X_train = self._cat_transform(X_train)
            
            if eval_set is not None:
                X_val, y_val = eval_set
                X_val = self._cat_transform(X_val)
                eval_set = (X_val, y_val)
        
        y_train_transformed = 2 * y_train - 1
        
        train_predictions = np.zeros(y_train.shape[0])
        
        if eval_set is not None:
            X_val, y_val = eval_set
            y_val_transformed = 2 * y_val - 1
            val_predictions = np.zeros(X_val.shape[0])
        
        best_score = -np.inf if self.eval_metric == 'roc_auc' else np.inf
        best_iteration = 0
        no_improve_count = 0
        
        iterator = range(self.n_estimators)
        if self.verbose:
            iterator = tqdm(iterator, desc="Training Boosting")
        
        for i in iterator:
            model, gamma, train_predictions = self.partial_fit(
                X_train, y_train_transformed, train_predictions
            )
            
            self.models.append(model)
            self.gammas.append(gamma)
            
            train_loss = self.loss_fn(y_train_transformed, train_predictions)
            self.history["train_loss"].append(train_loss)
            
            train_proba = self.sigmoid(train_predictions)
            train_roc_auc = roc_auc_score(y_train, train_proba)
            self.history["train_roc_auc"].append(train_roc_auc)
            
            if eval_set is not None:
                val_predictions += self.learning_rate * gamma * model.predict(X_val)
                
                val_loss = self.loss_fn(y_val_transformed, val_predictions)
                self.history["val_loss"].append(val_loss)
                
                val_proba = self.sigmoid(val_predictions)
                val_roc_auc = roc_auc_score(y_val, val_proba)
                self.history["val_roc_auc"].append(val_roc_auc)
                
                if self.eval_metric == 'roc_auc':
                    current_metric = val_roc_auc
                    is_better = current_metric > best_score
                else:
                    current_metric = val_loss
                    is_better = current_metric < best_score
                
                if is_better:
                    best_score = current_metric
                    best_iteration = i
                    no_improve_count = 0
                else:
                    no_improve_count += 1
                
                if (self.early_stopping_rounds > 0 and 
                    no_improve_count >= self.early_stopping_rounds):
                    if self.verbose:
                        print(f"Early stopping at iteration {i}")
                        print(f"Best iteration: {best_iteration}")
                    break
        
        if use_best_model and eval_set is not None:
            self.models = self.models[:best_iteration + 1]
            self.gammas = self.gammas[:best_iteration + 1]

    def _predict_raw(self, X):
        if self.cat_features:
            X = self._cat_transform(X)
        
        predictions = np.zeros(X.shape[0])
        for model, gamma in zip(self.models, self.gammas):
            predictions += self.learning_rate * gamma * model.predict(X)
        return predictions

    def predict_proba(self, X):
        raw_predictions = self._predict_raw(X)
        proba = self.sigmoid(raw_predictions)
        return np.vstack([1 - proba, proba]).T

    def predict(self, X, threshold=0.5):
        proba = self.predict_proba(X)[:, 1]
        return (proba >= threshold).astype(int)

    def find_optimal_gamma(self, y, old_predictions, new_predictions) -> float:
        gammas = np.linspace(start=0, stop=1, num=100)
        losses = [self.loss_fn(y, old_predictions + gamma * new_predictions) 
                 for gamma in gammas]
        return gammas[np.argmin(losses)]

    def score(self, X, y):
        return score(self, X, y)
        
    def plot_history(self, keys: str | Iterable[str]):
        if isinstance(keys, str):
            keys = [keys]
        
        fig, axes = plt.subplots(1, len(keys), figsize=(4*len(keys), 3))
        if len(keys) == 1:
            axes = [axes]
        
        for i, key in enumerate(keys):
            if key in self.history:
                axes[i].plot(self.history[key], label=key)
                axes[i].set_xlabel("Iteration")
                axes[i].set_ylabel(key)
                axes[i].set_title(f"{key} History")
                axes[i].legend()
                axes[i].grid(True)
            else:
                print(f"Warning: key '{key}' not found in history")
        
        plt.tight_layout()
        plt.show()