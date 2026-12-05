
"""Selección de redundancia aprendida exclusivamente durante fit."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class RedundancySelector(TransformerMixin, BaseEstimator):
    def __init__(self, threshold=0.8):
        self.threshold = threshold

    def fit(self, X, y):
        if not isinstance(X, pd.DataFrame):
            raise TypeError('El selector requiere columnas con nombre.')
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = len(X.columns)
        numeric = X.select_dtypes(include=np.number).columns.tolist()
        target = pd.Series(np.asarray(y), index=X.index)
        relevance = X[numeric].corrwith(target, method='spearman').abs().fillna(0)
        correlations = X[numeric].corr(method='spearman').abs()
        ranked = sorted(numeric, key=lambda col: (-relevance[col], numeric.index(col)))
        retained = []
        self.dropped_ = []
        for col in ranked:
            redundant_with = next((kept for kept in retained
                                   if correlations.loc[col, kept] > self.threshold), None)
            if redundant_with is None:
                retained.append(col)
            else:
                self.dropped_.append({'variable': col, 'conservada': redundant_with,
                                      'correlacion': float(correlations.loc[col, redundant_with])})
        self.selected_features_ = [col for col in X.columns if col in retained or col not in numeric]
        return self

    def transform(self, X):
        check_is_fitted(self, 'selected_features_')
        missing = set(self.selected_features_) - set(X.columns)
        if missing:
            raise ValueError('Faltan predictores seleccionados: ' + ', '.join(sorted(missing)))
        return X.loc[:, self.selected_features_].copy()

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, 'selected_features_')
        return np.asarray(self.selected_features_, dtype=object)

