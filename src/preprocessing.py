"""Leakage-safe preprocessing, spatial block splitting, and agro-spectral feature engineering."""

from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from src.data_loader import FEATURE_COLUMNS, load_clean_features


class AgroSpectralFeatureEngineer(BaseEstimator, TransformerMixin):
    """Add row-wise biophysical ratios without any cross-sample leakage."""

    def __init__(self, base_features: list[str] | None = None):
        self.base_features = base_features or list(FEATURE_COLUMNS)

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = pd.DataFrame(X, columns=self.base_features).copy()
        df["NIR_Red_Ratio"] = df["NIR_B08"] / (df["Red_B04"].abs() + 1e-4)
        df["SWIR_NIR_Stress_Ratio"] = df["SWIR1_B11"] / (df["NIR_B08"].abs() + 1e-4)
        return df.to_numpy(dtype=np.float64)

    def get_feature_names_out(self, input_features=None):
        base = list(input_features) if input_features is not None else list(self.base_features)
        return np.array(base + ["NIR_Red_Ratio", "SWIR_NIR_Stress_Ratio"], dtype=object)


@dataclass
class SpatialSplitData:
    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    meta_train: pd.DataFrame
    meta_val: pd.DataFrame
    meta_test: pd.DataFrame
    train_groups: np.ndarray


def spatial_train_val_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    meta: pd.DataFrame,
    n_cv_groups: int = 5,
) -> SpatialSplitData:
    """Split samples strictly by latitudinal row coordinate to prevent spatial leakage."""
    rows = meta["row"].to_numpy()
    p60 = np.percentile(rows, 60)
    p80 = np.percentile(rows, 80)

    train_mask = rows < p60
    val_mask = (rows >= p60) & (rows < p80)
    test_mask = rows >= p80

    train_rows = pd.Series(rows[train_mask])
    train_groups = pd.qcut(train_rows, q=n_cv_groups, labels=False, duplicates="drop").to_numpy()

    return SpatialSplitData(
        X_train=X.loc[train_mask].reset_index(drop=True),
        y_train=y.loc[train_mask].reset_index(drop=True),
        X_val=X.loc[val_mask].reset_index(drop=True),
        y_val=y.loc[val_mask].reset_index(drop=True),
        X_test=X.loc[test_mask].reset_index(drop=True),
        y_test=y.loc[test_mask].reset_index(drop=True),
        meta_train=meta.loc[train_mask].reset_index(drop=True),
        meta_val=meta.loc[val_mask].reset_index(drop=True),
        meta_test=meta.loc[test_mask].reset_index(drop=True),
        train_groups=train_groups,
    )


def build_feature_pipeline() -> Pipeline:
    """Create a leakage-free preprocessing pipeline fitted only on training folds."""
    return Pipeline([
        ("engineer", AgroSpectralFeatureEngineer()),
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler()),
    ])


def get_engineered_feature_names() -> list[str]:
    """Return the 23 output feature names produced by the preprocessing pipeline."""
    return list(AgroSpectralFeatureEngineer().get_feature_names_out())


def load_spatial_splits() -> SpatialSplitData:
    """Load clean features and return strict spatial Train / Val / Holdout splits."""
    X, y, meta = load_clean_features()
    return spatial_train_val_test_split(X, y, meta)
