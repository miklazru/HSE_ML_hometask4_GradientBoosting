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


class OrderedCatEncoder:
    """
    Ordered Target Encoding (CatBoost-style)
    Кодирует категории только по предыдущим объектам (без data leakage)
    """
    def __init__(self, weight: float = 10.0, random_state: Optional[int] = None):
        self.weight = weight
        self.random_state = random_state
        self.prior = None
        self.cumulative_sums: Dict[int, Dict[Any, float]] = {}
        self.cumulative_counts: Dict[int, Dict[Any, int]] = {}
        
    def fit_transform(self, X: np.ndarray, y: np.ndarray, cat_features: Iterable) -> np.ndarray:
        """
        Обучает и преобразует за один проход с учетом порядка
        Использует только предыдущие строки для кодирования каждой категории
        """
        if self.random_state is not None:
            np.random.seed(self.random_state)
        
        self.prior = np.mean(y)
        X_encoded = X.copy()
        
        for col_idx in cat_features:
            self.cumulative_sums[col_idx] = {}
            self.cumulative_counts[col_idx] = {}
        
        n_samples = X.shape[0]
        for i in range(n_samples):
            for col_idx in cat_features:
                cat_value = X[i, col_idx]
                
                cat_sum = self.cumulative_sums[col_idx].get(cat_value, 0.0)
                cat_count = self.cumulative_counts[col_idx].get(cat_value, 0)
                
                if cat_count > 0:
                    encoding = (cat_sum + self.weight * self.prior) / (cat_count + self.weight)
                else:
                    encoding = self.prior
                
                if X_encoded.dtype != float:
                    if i == 0:  
                        X_float = np.zeros(X.shape, dtype=float)
                        for j in range(X.shape[1]):
                            if j in cat_features:
                                X_float[:i, j] = X_encoded[:i, j].astype(float) if i > 0 else 0
                            else:
                                X_float[:i, j] = X_encoded[:i, j].astype(float) if i > 0 else 0
                        X_encoded = X_float
                    X_encoded[i, col_idx] = encoding
                else:
                    X_encoded[i, col_idx] = encoding
                
                self.cumulative_sums[col_idx][cat_value] = cat_sum + y[i]
                self.cumulative_counts[col_idx][cat_value] = cat_count + 1
        
        return X_encoded
    
    def transform(self, X: np.ndarray, cat_features: Iterable) -> np.ndarray:
        """
        Преобразует новые данные (например, тест)
        Использует всю статистику из обучающей выборки
        """
        X_encoded = X.copy()
        
        for col_idx in cat_features:
            if col_idx not in self.cumulative_sums:
                continue
                
            cat_sums = self.cumulative_sums[col_idx]
            cat_counts = self.cumulative_counts[col_idx]
            
            for i in range(X.shape[0]):
                cat_value = X[i, col_idx]
                
                if cat_value in cat_sums:
                    cat_sum = cat_sums[cat_value]
                    cat_count = cat_counts[cat_value]
                    encoding = (cat_sum + self.weight * self.prior) / (cat_count + self.weight)
                else:
                    encoding = self.prior
                
                if X_encoded.dtype != float:
                    if i == 0:
                        X_float = np.zeros(X.shape, dtype=float)
                        for j in range(X.shape[1]):
                            X_float[:, j] = X_encoded[:, j].astype(float)
                        X_encoded = X_float
                    X_encoded[i, col_idx] = encoding
                else:
                    X_encoded[i, col_idx] = encoding
        
        return X_encoded


class OrderedCatBoosting:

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
        ordered_encoding: bool = True,  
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
        self.ordered_encoding = ordered_encoding  
        self.cat_encoder = None

        self.models: list = []
        self.gammas: list = []
        self.history = defaultdict(list)

        self.sigmoid = lambda x: 1 / (1 + np.exp(-x))
        self.loss_fn = lambda y, z: -np.log(self.sigmoid(y * z)).mean()
        self.loss_derivative = lambda y, z: -y * (1 - self.sigmoid(y * z))
    
    def _cat_fit(self, X: np.ndarray, y: np.ndarray):
        """Построение счетчиков с ordered encoding"""
        if self.cat_features:
            self.cat_encoder = OrderedCatEncoder(
                weight=self.cat_weight,
                random_state=self.random_state
            )
            return self.cat_encoder.fit_transform(X, y, self.cat_features)
        return X
    
    def _cat_transform(self, X: np.ndarray) -> np.ndarray:
        """Применение счетчиков"""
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
            eval_set: Optional[Tuple] = None, 
            use_best_model: bool = False):
        
        if self.cat_features:
            if self.verbose:
                if self.ordered_encoding:
                    print(f"Applying ORDERED target encoding to categorical features: {self.cat_features}")
                else:
                    print(f"Applying REGULAR target encoding to categorical features: {self.cat_features}")
            
            if self.ordered_encoding:
                X_train = self._cat_fit(X_train, y_train)
            else:
                self.cat_encoder = OrderedCatEncoder(weight=self.cat_weight)
                self.cat_encoder.fit_transform(X_train, y_train, self.cat_features)
                X_train = self.cat_encoder.transform(X_train, self.cat_features)
            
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