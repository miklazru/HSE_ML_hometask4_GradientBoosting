from __future__ import annotations

from collections import defaultdict
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeRegressor
from tqdm import tqdm
from typing import Optional, Tuple, Iterable, Dict, Any, Union


class Quantizer:
    """
    Квантизатор (бинаризатор) признаков
    Преобразует непрерывные признаки в дискретные бины
    """
    
    def __init__(self, quantization_type: str = 'uniform', nbins: int = 255):
        """
        Parameters:
        -----------
        quantization_type : str
            'uniform' - равномерные бины
            'quantile' - бины по квантилям
        nbins : int
            Количество бинов
        """
        self.quantization_type = quantization_type
        self.nbins = nbins
        self.bin_edges = {}  # Границы бинов для каждого признака
        self.is_fitted = False
        
    def fit(self, X: np.ndarray, feature_indices: Optional[Iterable] = None):
        """
        Обучает квантизатор на данных X
        
        Parameters:
        -----------
        X : np.ndarray
            Обучающие данные
        feature_indices : Iterable, optional
            Индексы признаков для квантизации (если None, все числовые)
        """
        n_features = X.shape[1]
        
        if feature_indices is None:
            # По умолчанию квантизируем все признаки (кроме категориальных)
            feature_indices = range(n_features)
        
        for feat_idx in feature_indices:
            feature_values = X[:, feat_idx].astype(float)
            
            # Пропускаем NaN/Inf
            valid_mask = np.isfinite(feature_values)
            if not valid_mask.any():
                continue
            
            valid_values = feature_values[valid_mask]
            
            if self.quantization_type == 'uniform':
                # Равномерные бины
                min_val = valid_values.min()
                max_val = valid_values.max()
                
                if min_val == max_val:
                    # Все значения одинаковые
                    self.bin_edges[feat_idx] = np.array([min_val, max_val + 1e-10])
                else:
                    self.bin_edges[feat_idx] = np.linspace(min_val, max_val, self.nbins + 1)
            
            elif self.quantization_type == 'quantile':
                # Бины по квантилям
                if len(valid_values) < self.nbins:
                    # Если данных меньше чем бинов, используем уникальные значения
                    unique_vals = np.unique(valid_values)
                    self.bin_edges[feat_idx] = np.concatenate([
                        unique_vals,
                        [unique_vals[-1] + 1e-10]
                    ])
                else:
                    # Квантильные бины
                    percentiles = np.linspace(0, 100, self.nbins + 1)
                    self.bin_edges[feat_idx] = np.percentile(valid_values, percentiles)
                    # Гарантируем уникальность границ
                    self.bin_edges[feat_idx] = np.unique(self.bin_edges[feat_idx])
            
            else:
                raise ValueError(f"Unknown quantization_type: {self.quantization_type}")
        
        self.is_fitted = True
        return self
    
    def transform(self, X: np.ndarray, feature_indices: Optional[Iterable] = None) -> np.ndarray:
        """
        Преобразует данные в дискретные бины
        
        Parameters:
        -----------
        X : np.ndarray
            Данные для преобразования
        feature_indices : Iterable, optional
            Индексы признаков для квантизации
        
        Returns:
        --------
        X_quantized : np.ndarray
            Квантизованные данные
        """
        if not self.is_fitted:
            raise ValueError("Quantizer must be fitted before transform")
        
        X_quantized = X.copy().astype(float)
        n_features = X.shape[1]
        
        if feature_indices is None:
            feature_indices = range(n_features)
        
        for feat_idx in feature_indices:
            if feat_idx not in self.bin_edges:
                # Признак не был квантизован, оставляем как есть
                continue
            
            feature_values = X[:, feat_idx].astype(float)
            bin_edges = self.bin_edges[feat_idx]
            
            # Применяем digitize, но обрабатываем крайние случаи
            bins = np.digitize(feature_values, bin_edges, right=False)
            
            # Обработка значений вне диапазона
            bins[bins == 0] = 1  # Значения меньше min -> в первый бин
            bins[bins == len(bin_edges)] = len(bin_edges) - 1  # Значения больше max -> в последний бин
            
            # Преобразуем в 0-based индексы
            bins = bins - 1
            
            # Заменяем оригинальные значения
            X_quantized[:, feat_idx] = bins
        
        return X_quantized
    
    def fit_transform(self, X: np.ndarray, feature_indices: Optional[Iterable] = None) -> np.ndarray:
        """Обучение и преобразование за один шаг"""
        self.fit(X, feature_indices)
        return self.transform(X, feature_indices)


class Boosting:
    
    def __init__(
        self,
        base_model_class=DecisionTreeRegressor,
        base_model_params: Optional[dict] = None,
        n_estimators: int = 10,
        learning_rate: float = 0.1,
        # Параметры GOSS
        goss: bool = False,
        goss_k: float = 0.2,
        # Параметры бутстрапа
        subsample: float = 1.0,
        bagging_temperature: float = 1.0,
        bootstrap_type: str = 'Bernoulli',
        # Параметр случайного подмножества признаков
        rsm: float = 1.0,
        # Параметры квантизации
        quantization_type: Optional[str] = None,  # 'uniform' или 'quantile'
        nbins: int = 255,
        # Остальные параметры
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
            np.random.seed(random_state)
        
        self.n_estimators: int = n_estimators
        self.learning_rate: float = learning_rate
        
        # Параметры GOSS
        self.goss = goss
        self.goss_k = goss_k
        
        # Параметры бутстрапа
        self.subsample = subsample if not goss else 1.0
        self.bagging_temperature = bagging_temperature
        self.bootstrap_type = bootstrap_type
        self.rsm = rsm
        
        # НОВЫЕ ПАРАМЕТРЫ КВАНТИЗАЦИИ
        self.quantization_type = quantization_type
        self.nbins = nbins
        self.quantizer = None
        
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
        self.feature_indices_history = []

        self.sigmoid = lambda x: 1 / (1 + np.exp(-x))
        self.loss_fn = lambda y, z: -np.log(self.sigmoid(y * z)).mean()
        self.loss_derivative = lambda y, z: -y * (1 - self.sigmoid(y * z))
    
    def _apply_quantization(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        """
        Применяет квантизацию к данным
        
        Parameters:
        -----------
        X : np.ndarray
            Входные данные
        fit : bool
            Если True, обучает квантизатор
        
        Returns:
        --------
        X_processed : np.ndarray
            Обработанные данные
        """
        if self.quantization_type is None:
            return X
        
        if fit:
            # Определяем, какие признаки нужно квантизировать
            # (не квантизируем категориальные признаки)
            numeric_features = []
            for i in range(X.shape[1]):
                if i not in self.cat_features:
                    numeric_features.append(i)
            
            self.quantizer = Quantizer(
                quantization_type=self.quantization_type,
                nbins=self.nbins
            )
            
            return self.quantizer.fit_transform(X, numeric_features)
        else:
            if self.quantizer is not None:
                numeric_features = [i for i in range(X.shape[1]) if i not in self.cat_features]
                return self.quantizer.transform(X, numeric_features)
        
        return X
    
    # Методы _cat_fit, _cat_transform, _get_goss_indices, _get_bootstrap_indices,
    # _get_feature_subset, partial_fit остаются без изменений (как в предыдущей версии)
    
    def _cat_fit(self, X: np.ndarray, y: np.ndarray):
        if self.cat_features:
            self.cat_encoder = OrderedCatEncoder(
                weight=self.cat_weight,
                random_state=self.random_state
            )
            return self.cat_encoder.fit_transform(X, y, self.cat_features)
        return X
    
    def _cat_transform(self, X: np.ndarray) -> np.ndarray:
        if self.cat_encoder is not None and self.cat_features:
            return self.cat_encoder.transform(X, self.cat_features)
        return X
    
    def _get_goss_indices(self, residuals: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        n_samples = len(residuals)
        abs_residuals = np.abs(residuals)
        sorted_indices = np.argsort(abs_residuals)[::-1]
        
        n_top = int(n_samples * self.goss_k)
        top_indices = sorted_indices[:n_top]
        rest_indices = sorted_indices[n_top:]
        
        n_rest = len(rest_indices)
        n_sampled = int(n_rest * self.subsample)
        
        if n_sampled > 0:
            sampled_rest_indices = np.random.choice(
                rest_indices,
                size=n_sampled,
                replace=False
            )
        else:
            sampled_rest_indices = np.array([], dtype=int)
        
        selected_indices = np.concatenate([top_indices, sampled_rest_indices])
        sample_weights = np.ones(len(selected_indices))
        
        if len(sampled_rest_indices) > 0:
            compensation_factor = (1 - self.goss_k) / (len(sampled_rest_indices) / n_rest)
            top_mask = np.isin(selected_indices, top_indices)
            sample_weights[~top_mask] = compensation_factor
        
        return selected_indices, sample_weights
    
    def _get_bootstrap_indices(self, n_samples: int) -> np.ndarray:
        if self.subsample >= 1.0:
            return np.arange(n_samples)
        
        if self.bootstrap_type == 'Bernoulli':
            mask = np.random.random(n_samples) < self.subsample
            if mask.sum() == 0:
                mask[np.random.randint(0, n_samples)] = True
            indices = np.where(mask)[0]
            
        elif self.bootstrap_type == 'Bayesian':
            X = np.random.random(n_samples)
            weights = (-np.log(X + 1e-10)) ** self.bagging_temperature
            weights = weights / weights.sum()
            
            n_selected = int(n_samples * self.subsample)
            if n_selected == 0:
                n_selected = 1
            
            indices = np.random.choice(
                n_samples,
                size=n_selected,
                replace=True,
                p=weights
            )
        
        else:
            raise ValueError(f"Unknown bootstrap_type: {self.bootstrap_type}")
        
        return indices
    
    def _get_feature_subset(self, n_features: int) -> np.ndarray:
        if self.rsm >= 1.0:
            return np.arange(n_features)
        
        n_selected = max(1, int(n_features * self.rsm))
        feature_indices = np.random.choice(
            n_features,
            size=n_selected,
            replace=False
        )
        
        return np.sort(feature_indices)
    
    def partial_fit(self, X: np.ndarray, y: np.ndarray, predictions: np.ndarray, 
                   iteration: int = 0) -> Tuple[Any, float, np.ndarray]:
        n_samples, n_features = X.shape
        
        residuals = -self.loss_derivative(y, predictions)
        
        if self.goss:
            selected_indices, sample_weights = self._get_goss_indices(residuals)
        else:
            selected_indices = self._get_bootstrap_indices(n_samples)
            sample_weights = np.ones(len(selected_indices))
        
        if self.rsm < 1.0:
            feature_indices = self._get_feature_subset(n_features)
            self.feature_indices_history.append(feature_indices.copy())
        else:
            feature_indices = np.arange(n_features)
        
        X_sub = X[selected_indices][:, feature_indices] if len(feature_indices) < n_features else X[selected_indices]
        y_sub = y[selected_indices]
        residuals_sub = residuals[selected_indices]
        predictions_sub = predictions[selected_indices]
        
        model = self.base_model_class(**self.base_model_params)
        
        if self.goss:
            weighted_residuals = residuals_sub * sample_weights
            model.fit(X_sub, weighted_residuals, sample_weight=sample_weights)
        else:
            model.fit(X_sub, residuals_sub)
        
        X_selected = X[:, feature_indices] if len(feature_indices) < n_features else X
        new_predictions = model.predict(X_selected)
        
        gamma = self.find_optimal_gamma(y, predictions, new_predictions)
        updated_predictions = predictions + self.learning_rate * gamma * new_predictions
        
        return model, gamma, updated_predictions, feature_indices
    
    def fit(self, X_train: np.ndarray, y_train: np.ndarray, 
            eval_set: Optional[Tuple] = None, 
            use_best_model: bool = False):
        
        # 1. Применяем квантизацию (если нужно)
        if self.quantization_type is not None:
            if self.verbose:
                print(f"Applying {self.quantization_type} quantization with {self.nbins} bins")
            X_train = self._apply_quantization(X_train, fit=True)
            
            if eval_set is not None:
                X_val, y_val = eval_set
                X_val = self._apply_quantization(X_val, fit=False)
                eval_set = (X_val, y_val)
        
        # 2. Применяем target encoding если есть категориальные признаки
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
                X_train = self.cat_encoder.fit_transform(X_train, y_train, self.cat_features)
            
            if eval_set is not None:
                X_val, y_val = eval_set
                X_val = self._cat_transform(X_val)
                eval_set = (X_val, y_val)
        
        # Остальной код fit без изменений...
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
            model, gamma, train_predictions, feature_indices = self.partial_fit(
                X_train, y_train_transformed, train_predictions, i
            )
            
            self.models.append(model)
            self.gammas.append(gamma)
            
            train_loss = self.loss_fn(y_train_transformed, train_predictions)
            self.history["train_loss"].append(train_loss)
            
            train_proba = self.sigmoid(train_predictions)
            train_roc_auc = roc_auc_score(y_train, train_proba)
            self.history["train_roc_auc"].append(train_roc_auc)
            
            if eval_set is not None:
                if self.rsm < 1.0 and i < len(self.feature_indices_history):
                    X_val_selected = X_val[:, self.feature_indices_history[i]]
                    val_pred_increment = model.predict(X_val_selected)
                else:
                    val_pred_increment = model.predict(X_val)
                
                val_predictions += self.learning_rate * gamma * val_pred_increment
                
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
            self.feature_indices_history = self.feature_indices_history[:best_iteration + 1]
    
    def _predict_raw(self, X: np.ndarray) -> np.ndarray:
        # Применяем квантизацию если нужно
        if self.quantization_type is not None and self.quantizer is not None:
            X = self._apply_quantization(X, fit=False)
        
        if self.cat_features:
            X = self._cat_transform(X)
        
        predictions = np.zeros(X.shape[0])
        
        for i, (model, gamma) in enumerate(zip(self.models, self.gammas)):
            if self.rsm < 1.0 and i < len(self.feature_indices_history):
                X_selected = X[:, self.feature_indices_history[i]]
                predictions += self.learning_rate * gamma * model.predict(X_selected)
            else:
                predictions += self.learning_rate * gamma * model.predict(X)
        
        return predictions
    
    # Остальные методы без изменений
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raw_predictions = self._predict_raw(X)
        proba = self.sigmoid(raw_predictions)
        return np.vstack([1 - proba, proba]).T
    
    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        proba = self.predict_proba(X)[:, 1]
        return (proba >= threshold).astype(int)
    
    def find_optimal_gamma(self, y: np.ndarray, old_predictions: np.ndarray, 
                          new_predictions: np.ndarray) -> float:
        gammas = np.linspace(start=0, stop=1, num=100)
        losses = [self.loss_fn(y, old_predictions + gamma * new_predictions) 
                 for gamma in gammas]
        return gammas[np.argmin(losses)]
    
    def score(self, X: np.ndarray, y: np.ndarray) -> float:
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