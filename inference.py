
"""Contrato compartido por la app, las pruebas y el entrenamiento."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
NUMERIC = ['cylinders', 'displacement', 'horsepower', 'weight', 'acceleration', 'model_year']
FEATURES = NUMERIC + ['origin']
ORIGINS = ['europe', 'japan', 'usa']


def validate_inputs(frame):
    """Acepta faltantes numéricos, pero rechaza texto inválido e infinitos."""
    if len(frame) == 0 or len(frame) > 5000:
        raise ValueError('El archivo debe contener entre 1 y 5.000 vehículos.')
    missing = set(FEATURES) - set(frame.columns)
    if missing:
        raise ValueError('Faltan columnas: ' + ', '.join(sorted(missing)))
    if frame.columns.duplicated().any():
        raise ValueError('Hay nombres de columnas repetidos.')
    x = frame[FEATURES].copy()
    for col in NUMERIC:
        original = x[col].replace(r'^\s*$', np.nan, regex=True)
        numeric = pd.to_numeric(original, errors='coerce')
        if (original.notna() & numeric.isna()).any():
            raise ValueError(f'{col}: hay valores que no son números.')
        if np.isinf(numeric.to_numpy(dtype=float)).any():
            raise ValueError(f'{col}: no se permiten valores infinitos.')
        x[col] = numeric.astype(float)
    x['origin'] = x['origin'].astype('string').str.strip().str.lower()
    if (~x['origin'].isin(ORIGINS)).any():
        raise ValueError('origin debe ser europe, japan o usa.')
    for col in ['displacement', 'horsepower', 'weight', 'acceleration']:
        if (x[col].dropna() <= 0).any():
            raise ValueError(f'{col} debe ser mayor que cero, o estar vacío.')
    if (~x['cylinders'].dropna().isin([3, 4, 5, 6, 8])).any():
        raise ValueError('cylinders debe ser 3, 4, 5, 6 u 8.')
    year = x['model_year'].dropna()
    if ((year < 70) | (year > 82) | (year % 1 != 0)).any():
        raise ValueError('model_year debe estar entre 70 y 82 (1970–1982).')
    if x[NUMERIC].isna().all(axis=1).any():
        raise ValueError('Cada vehículo necesita al menos una característica numérica.')
    return x


def load_bundle(root=ROOT):
    metadata = json.loads((root / 'models/metadata.json').read_text(encoding='utf-8'))
    # Archivo propio, generado por train.py. La app nunca deserializa archivos subidos.
    model = joblib.load(root / 'models/mpg_pipeline.joblib')
    return model, metadata


def predict_frame(model, frame, metadata):
    x = validate_inputs(frame)
    pred = np.asarray(model.predict(x), dtype=float)
    if not np.isfinite(pred).all():
        raise ValueError('El modelo no pudo producir una predicción válida.')
    out = frame.copy()
    out['mpg_estimado'] = pred
    out['litros_100km_estimado'] = np.where(pred > 0, 235.214583 / pred, np.nan)
    warnings = []
    for col, bounds in metadata['training_ranges'].items():
        count = int(((x[col] < bounds['min']) | (x[col] > bounds['max'])).sum())
        if count:
            warnings.append(f'{col}: {count} valor(es) fuera del rango de entrenamiento.')
    if x[NUMERIC].isna().any().any():
        warnings.append('Los valores numéricos vacíos se imputaron con el pipeline entrenado.')
    if (pred <= 0).any():
        warnings.append('Hay predicciones no físicas; revise las características de entrada.')
    return out, warnings

