import copy
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yfinance as yf
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor


@dataclass(frozen=True)
class Config:
    ticker: str = "AAPL"
    start: str = "2018-01-01"
    end: str = "2026-12-01"      # fixed so that results are reproducible
    min_train: int = 756         # about 3 years before the first forecast
    val_size: int = 252          # used only for early stopping
    test_size: int = 126         # models are refitted about every 6 months
    lookback: int = 30           # LSTM sequence length
    cost_bps: float = 5.0        # cost per unit of turnover
    seed: int = 42


FEATURES = [
    "ret_1d", "ret_5d", "ret_21d", "vol_21d", "rsi_14", "macd_hist",
    "bb_width", "vix", "vix_change_5d", "term_spread",
]
MODELS = ["Ridge", "XGBoost", "LSTM", "Ensemble"]


# 1. Data

def load_data(cfg: Config) -> pd.DataFrame:
    """Daily adjusted close, VIX, and 10-year and 3-month Treasury yields."""
    symbols = {cfg.ticker: "close", "^VIX": "vix", "^TNX": "y10", "^IRX": "m3"}
    raw = yf.download(list(symbols), start=cfg.start, end=cfg.end,
                      auto_adjust=True, progress=False)
    if raw.empty:
        raise RuntimeError("No data downloaded. Check your connection.")
    data = raw["Close"].rename(columns=symbols)
    data = data[data["close"].notna()]
    data[["vix", "y10", "m3"]] = data[["vix", "y10", "m3"]].ffill()
    data = data.dropna()
    if len(data) < cfg.min_train + cfg.test_size:
        raise RuntimeError(f"Only {len(data)} rows available; not enough history.")
    return data


# 2. Features (each row uses information available at that day's close)

def build_features(data: pd.DataFrame) -> pd.DataFrame:
    close = data["close"]
    df = pd.DataFrame(index=data.index)
    df["ret_1d"] = close.pct_change()
    df["ret_5d"] = close.pct_change(5)
    df["ret_21d"] = close.pct_change(21)
    df["vol_21d"] = df["ret_1d"].rolling(21).std()

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    df["rsi_14"] = 100 * gain / (gain + loss + 1e-12)

    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    signal = macd.ewm(span=9, adjust=False).mean()
    df["macd_hist"] = (macd - signal) / close   # scaled so it is comparable over time

    df["bb_width"] = 4 * close.rolling(20).std() / close.rolling(20).mean()
    df["vix"] = data["vix"]
    df["vix_change_5d"] = data["vix"].diff(5)
    df["term_spread"] = data["y10"] - data["m3"]

    # Next day's return. It is unknown (NaN) for the latest row.
    df["target"] = close.shift(-1) / close - 1
    return df.dropna(subset=FEATURES)



# 3. Models

def make_xgb(**kwargs) -> XGBRegressor:
    return XGBRegressor(n_estimators=300, max_depth=2, learning_rate=0.02,
                        subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0,
                        early_stopping_rounds=20, n_jobs=1, **kwargs)


class LSTMRegressor(nn.Module):
    def __init__(self, n_features: int, hidden: int = 16):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return self.head(h[-1]).squeeze(-1)


def make_sequences(x: np.ndarray, rows: np.ndarray, lookback: int) -> torch.Tensor:
    """One sequence per row, ending on (and including) that row."""
    return torch.tensor(np.stack([x[i - lookback + 1:i + 1] for i in rows]),
                        dtype=torch.float32)


def fit_predict_lstm(x, y, train, val, test, cfg: Config) -> np.ndarray:
    torch.manual_seed(cfg.seed)
    train = train[train >= cfg.lookback - 1]
    y_mean, y_std = y[train].mean(), y[train].std()
    y_scaled = torch.tensor((y - y_mean) / y_std, dtype=torch.float32)

    x_train = make_sequences(x, train, cfg.lookback)
    x_val = make_sequences(x, val, cfg.lookback)
    model = LSTMRegressor(x.shape[1])
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.MSELoss()

    best_loss, best_state, patience = float("inf"), None, 0
    for _ in range(60):
        model.train()
        for batch in torch.randperm(len(train)).split(64):
            optimiser.zero_grad()
            loss_fn(model(x_train[batch]), y_scaled[train][batch]).backward()
            optimiser.step()

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(x_val), y_scaled[val]).item()
        if val_loss < best_loss:
            best_loss, best_state, patience = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            patience += 1
            if patience >= 8:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        preds = model(make_sequences(x, test, cfg.lookback)).numpy()
    return preds * y_std + y_mean


# 4. Walk-forward evaluation

def walk_forward(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Refit on an expanding window and forecast only unseen observations."""
    x_raw, y = df[FEATURES].to_numpy(), df["target"].to_numpy()
    folds = []

    for start in range(cfg.min_train, len(df), cfg.test_size):
        test = np.arange(start, min(start + cfg.test_size, len(df)))
        train = np.arange(0, start - cfg.val_size)
        val = np.arange(start - cfg.val_size, start)
        print(f"  Forecasting from {df.index[start].date()}")

        # Scaling statistics come from the training window only
        x = StandardScaler().fit(x_raw[train]).transform(x_raw)

        fold = pd.DataFrame(index=df.index[test])
        fold["target"] = y[test]
        fold["Benchmark"] = y[:start].mean()      # historical mean return
        fold["Ridge"] = Ridge(alpha=10.0).fit(x[train], y[train]).predict(x[test])

        xgb = make_xgb(objective="reg:squarederror", random_state=cfg.seed)
        xgb.fit(x[train], y[train], eval_set=[(x[val], y[val])], verbose=False)
        fold["XGBoost"] = xgb.predict(x[test])

        fold["LSTM"] = fit_predict_lstm(x, y, train, val, test, cfg)
        fold["Ensemble"] = fold[["Ridge", "XGBoost", "LSTM"]].mean(axis=1)

        # 10th and 90th percentile forecasts (an 80% prediction interval)
        bounds = []
        for alpha in (0.1, 0.9):
            q = make_xgb(objective="reg:quantileerror", quantile_alpha=alpha,
                         random_state=cfg.seed)
            q.fit(x[train], y[train], eval_set=[(x[val], y[val])], verbose=False)
            bounds.append(q.predict(x[test]))
        fold["q10"] = np.minimum(*bounds)
        fold["q90"] = np.maximum(*bounds)
        folds.append(fold)

    return pd.concat(folds)



# 5. Forecast accuracy and backtest

def forecast_metrics(results: pd.DataFrame) -> pd.DataFrame:
    r = results.dropna(subset=["target"])
    benchmark_sse = ((r["target"] - r["Benchmark"]) ** 2).sum()
    rows = {}
    for name in ["Benchmark"] + MODELS:
        error = r["target"] - r[name]
        rows[name] = {
            "RMSE": np.sqrt((error ** 2).mean()),
            "OOS R2": 1 - (error ** 2).sum() / benchmark_sse,
            "Hit rate": (np.sign(r[name]) == np.sign(r["target"])).mean(),
            "IC (rank)": r[name].corr(r["target"], method="spearman")
                         if name != "Benchmark" else np.nan,
        }
    return pd.DataFrame(rows).T


def backtest(results: pd.DataFrame, cfg: Config):
    """Long when the forecast is positive, otherwise in cash (earning zero)."""
    r = results.dropna(subset=["target"])
    positions = pd.DataFrame({m: (r[m] > 0).astype(float) for m in MODELS})
    positions.insert(0, "Buy & Hold", 1.0)
    turnover = positions.diff().abs()
    turnover.iloc[0] = positions.iloc[0]          # cost of the first entry
    returns = positions.mul(r["target"], axis=0) - turnover * cfg.cost_bps / 1e4

    equity = (1 + returns).cumprod()
    drawdown = equity / equity.cummax().clip(lower=1.0) - 1
    stats = pd.DataFrame({
        "Ann. return": equity.iloc[-1] ** (252 / len(returns)) - 1,
        "Ann. vol": returns.std() * np.sqrt(252),
        "Sharpe (rf=0)": returns.mean() / returns.std() * np.sqrt(252),
        "Max drawdown": drawdown.min(),
        "Turnover / yr": turnover.mean() * 252,
        "Time invested": positions.mean(),
    })
    return stats, equity, drawdown


# 6. Report

def plot_results(equity, drawdown, cfg: Config) -> None:
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(12, 8), sharex=True,
                                      gridspec_kw={"height_ratios": [2, 1]})
    for name in equity.columns:
        style = {"color": "black", "lw": 2} if name == "Buy & Hold" else {"lw": 1.2}
        top.plot(equity.index, equity[name], label=name, **style)
        bottom.plot(drawdown.index, drawdown[name], **style)
    top.set_title(f"{cfg.ticker}: out-of-sample growth of $1, net of costs")
    bottom.set_title("Drawdown")
    top.legend()
    top.grid(alpha=0.3)
    bottom.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("backtest.png", dpi=150)


def main(cfg: Config = Config()) -> None:
    np.random.seed(cfg.seed)
    torch.set_num_threads(1)

    print("Loading data...")
    df = build_features(load_data(cfg))

    print("Running walk-forward evaluation...")
    results = walk_forward(df, cfg)

    accuracy = forecast_metrics(results)
    stats, equity, drawdown = backtest(results, cfg)
    scored = results.dropna(subset=["target"])
    coverage = scored["target"].between(scored["q10"], scored["q90"]).mean()

    print(f"\nOut-of-sample period: {scored.index[0].date()} to {scored.index[-1].date()}")
    print("\nFORECAST ACCURACY\n", accuracy.to_string(float_format="{:.4f}".format))
    print("\nBACKTEST (net of costs)\n", stats.to_string(float_format="{:.3f}".format))
    print(f"\n80% prediction interval coverage: {coverage:.1%} (target: 80%)")

    last = results.iloc[-1]
    print(f"\nForecast for the session after {results.index[-1].date()}: "
          f"{last['Ensemble']:+.3%} (80% interval {last['q10']:+.2%} to {last['q90']:+.2%})")

    results.to_csv("forecasts.csv")
    accuracy.to_csv("forecast_metrics.csv")
    stats.to_csv("backtest_metrics.csv")
    plot_results(equity, drawdown, cfg)
    print("\nSaved forecasts.csv, forecast_metrics.csv, backtest_metrics.csv, backtest.png")


if __name__ == "__main__":
    main()