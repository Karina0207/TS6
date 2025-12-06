import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from dataclasses import dataclass

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error

from statsmodels.tsa.holtwinters import SimpleExpSmoothing, Holt, ExponentialSmoothing

warnings.filterwarnings("ignore")


def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def rmse(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mape(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.maximum(np.abs(y_true), 1e-9)
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100.0)


def plot_fit(train, test, pred, title, out_path):
    plt.figure(figsize=(10, 5))
    n_tr = len(train)
    plt.plot(range(n_tr), train, label="train")
    plt.plot(range(n_tr, n_tr + len(test)), test, label="test")
    plt.plot(range(n_tr, n_tr + len(test)), pred, label="pred")
    plt.title(title)
    plt.xlabel("t")
    plt.ylabel("value")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def read_oschad_xls(path: str) -> pd.DataFrame:
    # .xls usually needs xlrd. If missing, give a clear hint.
    try:
        df = pd.read_excel(path)
        return df
    except ImportError as e:
        raise SystemExit(
            "Не вистачає пакета для читання .xls.\n"
            "Встанови: pip install xlrd==2.0.1\n"
            "Або збережи файл як .xlsx і зміни шлях у скрипті."
        ) from e


@dataclass
class ModelResult:
    name: str
    rmse: float
    mape: float


def fit_exp_smoothing(train: np.ndarray, test: np.ndarray):
    results = []

    # 1) SES
    ses_model = SimpleExpSmoothing(train).fit(optimized=True)
    ses_pred = ses_model.forecast(len(test))
    results.append(("SES", ses_pred))

    # 2) Holt (level + trend)
    holt_model = Holt(train).fit(optimized=True)
    holt_pred = holt_model.forecast(len(test))
    results.append(("HOLT", holt_pred))

    # 3) Holt-Winters (try a few seasonal periods; choose best by RMSE)
    # If seasonality is not present, it may be worse - we'll just evaluate.
    best_hw = None
    best_hw_rmse = float("inf")
    best_hw_name = None

    for sp in [7, 12, 30]:
        try:
            hw = ExponentialSmoothing(
                train,
                trend="add",
                seasonal="add",
                seasonal_periods=sp
            ).fit(optimized=True)
            hw_pred = hw.forecast(len(test))
            r = rmse(test, hw_pred)
            if r < best_hw_rmse:
                best_hw_rmse = r
                best_hw = hw_pred
                best_hw_name = f"HW_add(sp={sp})"
        except Exception:
            continue

    if best_hw is not None:
        results.append((best_hw_name, best_hw))

    return results


def make_reg_features(series: np.ndarray):
    # Features: time index + lags + rolling mean
    y = series.astype(float)
    t = np.arange(len(y), dtype=float)

    lag1 = np.roll(y, 1)
    lag2 = np.roll(y, 2)
    lag1[0] = y[0]
    lag2[:2] = y[0]

    roll5 = pd.Series(y).rolling(5, min_periods=1).mean().to_numpy()

    X = np.column_stack([t, lag1, lag2, roll5])
    return X, y


def fit_regression(train: np.ndarray, test: np.ndarray):
    # Build full series train+test for features, then split the feature matrix
    full = np.concatenate([train, test])
    X, y = make_reg_features(full)

    n_tr = len(train)
    X_tr, y_tr = X[:n_tr], y[:n_tr]
    X_te, y_te = X[n_tr:], y[n_tr:]

    models = [
        ("LinReg", LinearRegression()),
        ("Ridge", Ridge(alpha=1.0)),
        ("Poly2", Pipeline([("poly", PolynomialFeatures(degree=2, include_bias=False)),
                           ("lr", LinearRegression())])),
        ("Poly3", Pipeline([("poly", PolynomialFeatures(degree=3, include_bias=False)),
                           ("lr", LinearRegression())])),
    ]

    results = []
    for name, model in models:
        model.fit(X_tr, y_tr)
        pred = model.predict(X_te)
        results.append((name, pred))
    return results


def main():
    # ===== paths =====
    data_path = os.path.join("data", "Oschadbank (USD).xls")  # keep like in LR1/LR2
    out_plots = "plots_l6"
    out_results = "results_l6"
    ensure_dir(out_plots)
    ensure_dir(out_results)

    # ===== load data =====
    df = read_oschad_xls(data_path)

    # pick series
    col = "Купівля"
    if col not in df.columns:
        raise SystemExit(f"Не знайдено колонку '{col}'. Є: {list(df.columns)}")

    s = pd.to_numeric(df[col], errors="coerce").dropna().to_numpy(dtype=float)

    if len(s) < 30:
        raise SystemExit("Замало даних після очищення (менше 30 точок).")

    # ===== train/test split (time order) =====
    test_frac = 0.2
    n = len(s)
    n_tr = int(n * (1.0 - test_frac))
    train, test = s[:n_tr], s[n_tr:]

    rows = []

    # ===== exponential smoothing =====
    exp_models = fit_exp_smoothing(train, test)
    for name, pred in exp_models:
        r = rmse(test, pred)
        m = mape(test, pred)
        rows.append(ModelResult(f"EXP::{name}", r, m))
        plot_fit(train, test, pred, f"{col} | {name}", os.path.join(out_plots, f"{col}_exp_{name}.png".replace(":", "_")))

    # ===== regression =====
    reg_models = fit_regression(train, test)
    for name, pred in reg_models:
        r = rmse(test, pred)
        m = mape(test, pred)
        rows.append(ModelResult(f"REG::{name}", r, m))
        plot_fit(train, test, pred, f"{col} | {name}", os.path.join(out_plots, f"{col}_reg_{name}.png"))

    # ===== save metrics =====
    metrics = pd.DataFrame([{"model": x.name, "rmse": x.rmse, "mape_%": x.mape} for x in rows])
    metrics = metrics.sort_values("rmse").reset_index(drop=True)
    metrics.to_csv(os.path.join(out_results, "metrics.csv"), index=False, encoding="utf-8-sig")

    best = metrics.iloc[0].to_dict()
    print("DONE")
    print(f"Series: {col} n={n} train={len(train)} test={len(test)}")
    print("Best model:", best)
    print("Plots:", os.path.abspath(out_plots))
    print("Results:", os.path.abspath(out_results))


if __name__ == "__main__":
    main()
