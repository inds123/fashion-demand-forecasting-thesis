#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

try:
    from lightgbm import LGBMRegressor
except Exception:
    LGBMRegressor = None

try:
    from scipy.stats import norm, wilcoxon
except Exception:
    norm = None
    wilcoxon = None


def safe_wape(y_true: pd.Series, y_pred: pd.Series) -> float:
    denom = np.abs(y_true).sum()
    if denom == 0:
        return np.nan
    return float(np.abs(y_true - y_pred).sum() / denom)


def compute_metrics(df: pd.DataFrame, y_col: str = "target", p_col: str = "prediction") -> dict:
    y_true = df[y_col].to_numpy()
    y_pred = df[p_col].to_numpy()
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "WAPE": safe_wape(df[y_col], df[p_col]),
    }


def choose_model(model_name: str) -> object:
    if LGBMRegressor is not None:
        presets = {
            # More regularized baseline/trend variants for stability.
            "Model_A_baseline": dict(
                n_estimators=700,
                learning_rate=0.03,
                num_leaves=31,
                max_depth=4,
                min_child_samples=80,
                reg_alpha=1.5,
                reg_lambda=3.0,
                subsample=0.8,
                colsample_bytree=0.8,
            ),
            "Model_B_baseline_trend": dict(
                n_estimators=700,
                learning_rate=0.03,
                num_leaves=31,
                max_depth=4,
                min_child_samples=80,
                reg_alpha=1.5,
                reg_lambda=3.0,
                subsample=0.8,
                colsample_bytree=0.8,
            ),
            # Sentiment model remains strongest and should keep higher capacity.
            "Model_C_baseline_sentiment": dict(
                n_estimators=1600,
                learning_rate=0.03,
                num_leaves=31,
                max_depth=-1,
                min_child_samples=120,
                reg_alpha=2.0,
                reg_lambda=0.5,
                subsample=1.0,
                colsample_bytree=1.0,
            ),
            "Model_D_raw_full": dict(
                n_estimators=900,
                learning_rate=0.08,
                num_leaves=31,
                max_depth=10,
                min_child_samples=10,
                reg_alpha=1.0,
                reg_lambda=0.5,
                subsample=0.9,
                colsample_bytree=0.7,
            ),
        }
        final_params = presets.get(
            model_name,
            dict(
                n_estimators=900,
                learning_rate=0.03,
                num_leaves=31,
                max_depth=6,
                min_child_samples=40,
                reg_alpha=0.5,
                reg_lambda=1.0,
                subsample=0.9,
                colsample_bytree=0.9,
            ),
        )
        final_params.update({"random_state": 42, "verbosity": -1})
        return LGBMRegressor(**final_params)
    from sklearn.ensemble import HistGradientBoostingRegressor

    return HistGradientBoostingRegressor(random_state=42)


def read_mapping(mapping_path: Path) -> dict:
    with mapping_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_m5_weekly(data_dir: Path) -> pd.DataFrame:
    sales_path = data_dir / "m5" / "sales_train_validation.csv"
    calendar_path = data_dir / "m5" / "calendar.csv"
    prices_path = data_dir / "m5" / "sell_prices.csv"

    sales = pd.read_csv(sales_path)
    calendar = pd.read_csv(calendar_path, parse_dates=["date"])

    d_cols = [c for c in sales.columns if c.startswith("d_")]
    item_to_cat = sales[["item_id", "cat_id"]].drop_duplicates()

    # Aggregate before reshaping to keep memory manageable.
    demand_by_cat = sales.groupby("cat_id")[d_cols].sum().T.reset_index()
    demand_by_cat = demand_by_cat.rename(columns={"index": "d"})
    demand_long = demand_by_cat.melt(id_vars=["d"], var_name="m5_category", value_name="demand_units")
    demand_long = demand_long.merge(calendar[["d", "date", "wm_yr_wk"]], on="d", how="left")
    weekly_demand = (
        demand_long.groupby(["wm_yr_wk", "m5_category"], as_index=False)["demand_units"].sum()
    )
    weekly_date = calendar.groupby("wm_yr_wk", as_index=False)["date"].min().rename(columns={"date": "week_start"})
    weekly_demand = weekly_demand.merge(weekly_date, on="wm_yr_wk", how="left")
    weekly_demand["week_start"] = weekly_demand["week_start"].dt.to_period("W-SUN").dt.start_time

    prices = pd.read_csv(prices_path)
    prices = prices.merge(item_to_cat, on="item_id", how="left")
    weekly_price = (
        prices.groupby(["wm_yr_wk", "cat_id"], as_index=False)["sell_price"].mean().rename(columns={"cat_id": "m5_category"})
    )

    weekly_flags = calendar.groupby("wm_yr_wk", as_index=False).agg(
        snap_ca=("snap_CA", "max"),
        snap_tx=("snap_TX", "max"),
        snap_wi=("snap_WI", "max"),
        has_event=(
            "event_name_1",
            lambda s: int(s.notna().any()),
        ),
    )

    panel = weekly_demand.merge(weekly_price, on=["wm_yr_wk", "m5_category"], how="left")
    panel = panel.merge(weekly_flags, on="wm_yr_wk", how="left")
    panel = panel.sort_values(["m5_category", "week_start"])
    panel["sell_price"] = panel.groupby("m5_category")["sell_price"].ffill()
    panel["price_pct_change"] = panel.groupby("m5_category")["sell_price"].pct_change().fillna(0.0)
    return panel


def map_m5_to_fashion(panel: pd.DataFrame, mapping: dict) -> pd.DataFrame:
    map_dict = mapping["m5_cat_to_fashion"]
    panel["fashion_category"] = panel["m5_category"].map(map_dict).fillna("ACCESSORIES_JEWELRY_OTHER")
    grouped = (
        panel.groupby(["week_start", "fashion_category"], as_index=False)
        .agg(
            demand_units=("demand_units", "sum"),
            sell_price=("sell_price", "mean"),
            price_pct_change=("price_pct_change", "mean"),
            snap_ca=("snap_ca", "max"),
            snap_tx=("snap_tx", "max"),
            snap_wi=("snap_wi", "max"),
            has_event=("has_event", "max"),
        )
    )
    return grouped


def _classify_text_to_category(text: str, keyword_map: dict) -> str:
    t = (text or "").lower()
    for kw, category in keyword_map.items():
        if kw in t:
            return category
    return "ACCESSORIES_JEWELRY_OTHER"


def _normalize_sentiment(series: pd.Series) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce")
    if s.dropna().empty:
        return pd.Series(0.5, index=series.index, dtype="float64")
    s_min = float(s.min(skipna=True))
    s_max = float(s.max(skipna=True))
    # Keep probability-style inputs unchanged.
    if s_min >= 0.0 and s_max <= 1.0:
        return s.clip(0.0, 1.0)
    if np.isclose(s_max, s_min):
        return pd.Series(0.5, index=series.index, dtype="float64")
    # Map bounded rating scales (e.g., 1-5) to [0, 1].
    return ((s - s_min) / (s_max - s_min)).clip(0.0, 1.0)


def _estimate_total_rows(csv_path: Path) -> int:
    # Fast pass to support spread sampling across the full file.
    with csv_path.open("r", encoding="utf-8", errors="replace") as f:
        total_lines = sum(1 for _ in f)
    return max(total_lines - 1, 0)


def load_amazon_weekly(data_dir: Path, mapping: dict, sample_rows: int | None) -> pd.DataFrame:
    amazon_path = data_dir / "amazon" / "amazon-fashion-800k+-user-reviews-dataset.csv"
    use_cols = ["rating", "title", "text", "timestamp"]
    keyword_map = mapping["amazon_keyword_to_fashion"]

    total_rows = _estimate_total_rows(amazon_path) if sample_rows is not None else 0
    sample_step = 1
    if sample_rows is not None and total_rows > sample_rows and sample_rows > 0:
        sample_step = max(int(total_rows / sample_rows), 1)

    rows_read = 0
    rows_kept = 0
    global_row = 0
    chunks = []
    for chunk in pd.read_csv(
        amazon_path,
        usecols=use_cols,
        chunksize=120_000,
        encoding_errors="replace",
    ):
        if sample_rows is not None and rows_kept >= sample_rows:
            break
        rows_read += len(chunk)
        if sample_rows is not None:
            idx = np.arange(global_row, global_row + len(chunk))
            keep_mask = (idx % sample_step) == 0
            chunk = chunk.loc[keep_mask].copy()
            remaining = sample_rows - rows_kept
            if remaining <= 0:
                break
            if len(chunk) > remaining:
                chunk = chunk.iloc[:remaining].copy()
            rows_kept += len(chunk)
        global_row += len(keep_mask) if sample_rows is not None else len(chunk)

        if chunk.empty:
            continue

        chunk = chunk.dropna(subset=["rating", "timestamp"])
        chunk["timestamp"] = pd.to_numeric(chunk["timestamp"], errors="coerce")
        chunk = chunk.dropna(subset=["timestamp"])
        chunk["date"] = pd.to_datetime(chunk["timestamp"], unit="ms", errors="coerce")
        chunk = chunk.dropna(subset=["date"])

        txt = chunk["title"].fillna("") + " " + chunk["text"].fillna("")
        chunk["fashion_category"] = txt.apply(lambda x: _classify_text_to_category(x, keyword_map))
        chunk["sentiment_score"] = _normalize_sentiment(chunk["rating"])
        chunk["week_start"] = chunk["date"].dt.to_period("W-SUN").dt.start_time
        chunks.append(
            chunk[["week_start", "fashion_category", "sentiment_score"]]
            .groupby(["week_start", "fashion_category"], as_index=False)
            .agg(sentiment_sum=("sentiment_score", "sum"), review_count=("sentiment_score", "size"))
        )

    if not chunks:
        return pd.DataFrame(columns=["week_start", "fashion_category", "sentiment_score", "review_count"])

    weekly = pd.concat(chunks, ignore_index=True)
    weekly = (
        weekly.groupby(["week_start", "fashion_category"], as_index=False)
        .agg(sentiment_sum=("sentiment_sum", "sum"), review_count=("review_count", "sum"))
        .sort_values(["fashion_category", "week_start"])
    )
    weekly["sentiment_score"] = weekly["sentiment_sum"] / weekly["review_count"].clip(lower=1.0)
    weekly = weekly.drop(columns=["sentiment_sum"])
    weekly["sentiment_momentum"] = weekly.groupby("fashion_category")["sentiment_score"].diff().fillna(0.0)
    print(
        "Sentiment score distribution:",
        {
            "min": float(weekly["sentiment_score"].min()),
            "max": float(weekly["sentiment_score"].max()),
            "mean": float(weekly["sentiment_score"].mean()),
        },
    )
    return weekly


def load_trends_weekly(data_dir: Path) -> pd.DataFrame:
    trends_path = data_dir / "google" / "trends.csv"
    trends = pd.read_csv(trends_path, parse_dates=["date"])
    trends = trends.rename(columns={"category": "fashion_category", "trend": "trend_index"})
    trends["week_start"] = trends["date"].dt.to_period("W-SUN").dt.start_time
    trends = trends[["week_start", "fashion_category", "trend_index"]].copy()
    trends["trend_index"] = pd.to_numeric(trends["trend_index"], errors="coerce")
    trends = trends.sort_values(["fashion_category", "week_start"])
    # Many categories have long leading zero runs (missing early Google Trends history).
    # Treat those leading zeros as missing, then impute with interpolation + ffill/bfill.
    def _impute_group(s: pd.Series) -> pd.Series:
        s = s.copy()
        leading_zero_mask = s.eq(0.0).cumprod().astype(bool)
        s.loc[leading_zero_mask] = np.nan
        return s.interpolate(limit_direction="both").ffill().bfill().fillna(0.0)

    trends["trend_index"] = trends.groupby("fashion_category", group_keys=False)["trend_index"].apply(_impute_group)
    trends["trend_momentum"] = trends.groupby("fashion_category")["trend_index"].diff().fillna(0.0)
    return trends


def add_retail_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["fashion_category", "week_start"]).copy()
    for lag in (1, 2, 4, 8, 12, 26):
        df[f"demand_lag_{lag}"] = df.groupby("fashion_category")["demand_units"].shift(lag)
    shifted = df.groupby("fashion_category")["demand_units"].shift(1)
    # Leakage-safe rolling stats: use only t-1, t-2, ... (never current timestep).
    df["demand_roll4_mean"] = shifted.groupby(df["fashion_category"]).rolling(4).mean().reset_index(level=0, drop=True)
    df["demand_roll4_std"] = shifted.groupby(df["fashion_category"]).rolling(4).std().reset_index(level=0, drop=True)
    df["demand_roll8_mean"] = shifted.groupby(df["fashion_category"]).rolling(8).mean().reset_index(level=0, drop=True)
    df["demand_roll12_mean"] = shifted.groupby(df["fashion_category"]).rolling(12).mean().reset_index(level=0, drop=True)
    df["demand_ewm8"] = shifted.groupby(df["fashion_category"]).ewm(span=8, adjust=False).mean().reset_index(level=0, drop=True)
    week_num = df["week_start"].dt.isocalendar().week.astype(int)
    df["weekofyear_sin"] = np.sin(2 * np.pi * week_num / 52.0)
    df["weekofyear_cos"] = np.cos(2 * np.pi * week_num / 52.0)
    df["time_idx"] = ((df["week_start"] - df["week_start"].min()) / np.timedelta64(1, "W")).astype(float)
    df["target"] = df.groupby("fashion_category")["demand_units"].shift(-1)
    return df


def build_master_panel(data_dir: Path, mapping: dict, sample_rows: int | None) -> pd.DataFrame:
    m5 = load_m5_weekly(data_dir)
    panel = map_m5_to_fashion(m5, mapping)
    panel = add_retail_features(panel)
    trends = load_trends_weekly(data_dir)
    amazon = load_amazon_weekly(data_dir, mapping, sample_rows=sample_rows)

    panel = panel.merge(trends, on=["week_start", "fashion_category"], how="left")
    panel = panel.merge(amazon, on=["week_start", "fashion_category"], how="left")
    panel["trend_index"] = (
        panel.sort_values(["fashion_category", "week_start"])
        .groupby("fashion_category")["trend_index"]
        .transform(lambda s: s.interpolate(limit_direction="both").ffill().bfill())
        .fillna(0.0)
    )
    panel["trend_momentum"] = panel.groupby("fashion_category")["trend_index"].diff().fillna(0.0)
    panel["trend_lag_1"] = panel.groupby("fashion_category")["trend_index"].shift(1)
    panel["trend_roll4_mean"] = (
        panel.groupby("fashion_category")["trend_index"].shift(1).groupby(panel["fashion_category"]).rolling(4).mean().reset_index(level=0, drop=True)
    )
    panel["sentiment_score"] = panel["sentiment_score"].fillna(0.5)
    panel["sentiment_momentum"] = panel["sentiment_momentum"].fillna(0.0)
    panel["review_count"] = panel["review_count"].fillna(0.0)
    panel["sentiment_lag_1"] = panel.groupby("fashion_category")["sentiment_score"].shift(1)
    panel["sentiment_roll4_mean"] = (
        panel.groupby("fashion_category")["sentiment_score"].shift(1).groupby(panel["fashion_category"]).rolling(4).mean().reset_index(level=0, drop=True)
    )
    for col in ["trend_lag_1", "trend_roll4_mean", "sentiment_lag_1", "sentiment_roll4_mean"]:
        panel[col] = panel[col].fillna(panel[col].median(skipna=True))
    panel = panel.dropna(subset=["target", "demand_lag_1", "demand_lag_2", "demand_lag_4"])
    return panel.reset_index(drop=True)


def time_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    weeks = sorted(df["week_start"].unique())
    n = len(weeks)
    train_end = weeks[int(n * 0.7)]
    val_end = weeks[int(n * 0.85)]
    train = df[df["week_start"] <= train_end].copy()
    val = df[(df["week_start"] > train_end) & (df["week_start"] <= val_end)].copy()
    test = df[df["week_start"] > val_end].copy()
    return train, val, test


def prepare_xy(df: pd.DataFrame, feature_cols: list[str]) -> tuple[pd.DataFrame, pd.Series]:
    x = df[feature_cols].copy()
    x = pd.get_dummies(x, columns=["fashion_category"], drop_first=False)
    y = df["target"].copy()
    return x, y


def align_columns(train_x: pd.DataFrame, other_x: pd.DataFrame) -> pd.DataFrame:
    return other_x.reindex(columns=train_x.columns, fill_value=0.0)


def _sanitize_split_features(
    name: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[list[str], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    active_features = list(feature_cols)
    numeric_features = [c for c in feature_cols if c != "fashion_category"]
    split_frames = {"train": train_df.copy(), "val": val_df.copy(), "test": test_df.copy()}

    for col in numeric_features:
        train_col = split_frames["train"][col]
        all_nan_train = train_col.isna().all()
        all_zero_train = np.isclose(train_col.fillna(0.0).to_numpy(), 0.0).all()
        if all_nan_train or all_zero_train:
            if col in active_features:
                active_features.remove(col)
            reason = "all NaN" if all_nan_train else "all zero"
            print(f"[WARN] {name}: excluding feature '{col}' (train split is {reason}).")
            continue
        fill_value = float(train_col.median(skipna=True)) if train_col.notna().any() else 0.0
        for split_name, frame in split_frames.items():
            split_col = frame[col]
            if split_col.isna().all():
                print(f"[WARN] {name}: '{col}' is all NaN on {split_name}; imputing with {fill_value:.4f}.")
                frame[col] = fill_value
            elif np.isclose(split_col.fillna(0.0).to_numpy(), 0.0).all():
                print(f"[WARN] {name}: '{col}' is all zero on {split_name}; keeping with explicit warning.")
            else:
                frame[col] = split_col.fillna(fill_value)

    return active_features, split_frames["train"], split_frames["val"], split_frames["test"]


def run_variant(name: str, panel: pd.DataFrame, feature_cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_df, val_df, test_df = time_split(panel)
    active_features, train_df, val_df, test_df = _sanitize_split_features(
        name=name,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        feature_cols=feature_cols,
    )
    print(f"\n{name} feature columns before fit ({len(active_features)}): {active_features}")
    train_x, train_y = prepare_xy(train_df, active_features)
    val_x, val_y = prepare_xy(val_df, active_features)
    test_x, test_y = prepare_xy(test_df, active_features)
    val_x = align_columns(train_x, val_x)
    test_x = align_columns(train_x, test_x)

    model = choose_model(name)
    if LGBMRegressor is not None:
        model.fit(train_x, train_y)
    else:
        model.fit(train_x, train_y)

    pred_train = model.predict(train_x)
    pred_val = model.predict(val_x)
    pred_test = model.predict(test_x)

    if LGBMRegressor is not None and hasattr(model, "feature_importances_"):
        fi = (
            pd.DataFrame({"feature": train_x.columns, "importance": model.feature_importances_})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )
        print(f"{name} top feature importances:\n{fi.head(12).to_string(index=False)}")
        if name == "Model_B_baseline_trend":
            trend_fi = fi[fi["feature"].isin(["trend_index", "trend_momentum"])]
            print(f"{name} trend feature importances:\n{trend_fi.to_string(index=False)}")

    train_out = train_df.copy()
    val_out = val_df.copy()
    test_out = test_df.copy()
    train_out["prediction"] = pred_train
    val_out["prediction"] = pred_val
    test_out["prediction"] = pred_test
    train_out["model"] = name
    val_out["model"] = name
    test_out["model"] = name
    train_out["split"] = "train"
    val_out["split"] = "val"
    test_out["split"] = "test"

    predictions = pd.concat([train_out, val_out, test_out], ignore_index=True)
    metrics = []
    for split_name, split_df in [("train", train_out), ("val", val_out), ("test", test_out)]:
        row = {"model": name, "split": split_name}
        row.update(compute_metrics(split_df))
        metrics.append(row)
    return pd.DataFrame(metrics), predictions


def run_wilcoxon(all_predictions: pd.DataFrame) -> pd.DataFrame:
    baseline = all_predictions[all_predictions["model"] == "Model_A_baseline"].copy()
    results = []
    if wilcoxon is None:
        return pd.DataFrame(columns=["model", "split", "statistic", "pvalue", "note"])
    for model_name in sorted(all_predictions["model"].unique()):
        if model_name == "Model_A_baseline":
            continue
        for split in ("val", "test"):
            a = baseline[baseline["split"] == split][["week_start", "fashion_category", "target", "prediction"]].copy()
            b = all_predictions[(all_predictions["model"] == model_name) & (all_predictions["split"] == split)][
                ["week_start", "fashion_category", "target", "prediction"]
            ].copy()
            merged = a.merge(
                b,
                on=["week_start", "fashion_category", "target"],
                suffixes=("_a", "_b"),
                how="inner",
            )
            if merged.empty:
                continue
            err_a = np.abs(merged["target"] - merged["prediction_a"])
            err_b = np.abs(merged["target"] - merged["prediction_b"])
            if np.allclose(err_a.to_numpy(), err_b.to_numpy()):
                results.append(
                    {
                        "model": model_name,
                        "split": split,
                        "statistic": 0.0,
                        "pvalue": np.nan,
                        "note": "No error difference from baseline on overlapping rows",
                    }
                )
                continue
            stat, pvalue = wilcoxon(err_a, err_b, alternative="greater")
            results.append(
                {
                    "model": model_name,
                    "split": split,
                    "statistic": float(stat),
                    "pvalue": float(pvalue),
                    "note": "alternative=greater means model has lower errors than baseline",
                }
            )
    return pd.DataFrame(results)


def inventory_and_lca(
    all_predictions: pd.DataFrame,
    data_dir: Path,
    service_level: float,
    model_service_levels: dict[str, float] | None = None,
) -> pd.DataFrame:
    lca = pd.read_csv(
        data_dir / "lca" / "category_impacts.csv",
        usecols=[0, 1, 2],
        names=["fashion_category", "co2_per_unit", "water_per_unit"],
        header=0,
        engine="python",
        on_bad_lines="skip",
    )
    lca["co2_per_unit"] = pd.to_numeric(lca["co2_per_unit"], errors="coerce").fillna(0.0)
    lca["water_per_unit"] = pd.to_numeric(lca["water_per_unit"], errors="coerce").fillna(0.0)

    val_resid = all_predictions[all_predictions["split"] == "val"].copy()
    val_resid["resid"] = val_resid["target"] - val_resid["prediction"]
    sigma = (
        val_resid.groupby(["model", "fashion_category"], as_index=False)["resid"]
        .std()
        .rename(columns={"resid": "sigma"})
        .fillna(0.0)
    )
    sigma_diag = sigma.groupby("model", as_index=False).agg(mean_sigma=("sigma", "mean"), std_sigma=("sigma", "std"))
    print("Per-model sigma diagnostics:\n", sigma_diag.to_string(index=False))

    test_df = all_predictions[all_predictions["split"] == "test"].copy()
    test_df = test_df.merge(sigma, on=["model", "fashion_category"], how="left")
    test_df["sigma"] = test_df["sigma"].fillna(0.0)

    if norm is None:
        default_z = 1.64
    else:
        default_z = float(norm.ppf(service_level))
    if model_service_levels:
        test_df["service_level"] = test_df["model"].map(model_service_levels).fillna(service_level)
        test_df["z_value"] = test_df["service_level"].apply(lambda sl: float(norm.ppf(sl)) if norm is not None else default_z)
    else:
        test_df["service_level"] = service_level
        test_df["z_value"] = default_z
    test_df["base_stock"] = test_df["prediction"] + test_df["z_value"] * test_df["sigma"]
    test_df["overstock_units"] = (test_df["base_stock"] - test_df["target"]).clip(lower=0.0)
    test_df["stockout_units"] = (test_df["target"] - test_df["base_stock"]).clip(lower=0.0)

    impacts = test_df.merge(lca[["fashion_category", "co2_per_unit", "water_per_unit"]], on="fashion_category", how="left")
    impacts["co2_kg"] = impacts["overstock_units"] * impacts["co2_per_unit"].fillna(0.0)
    impacts["water_liters"] = impacts["overstock_units"] * impacts["water_per_unit"].fillna(0.0)
    summary = (
        impacts.groupby("model", as_index=False)
        .agg(
            overstock_units=("overstock_units", "sum"),
            stockout_units=("stockout_units", "sum"),
            co2_kg=("co2_kg", "sum"),
            water_liters=("water_liters", "sum"),
            service_level=("service_level", "mean"),
        )
        .sort_values("co2_kg")
    )
    summary = summary.merge(sigma_diag, on="model", how="left")
    return summary


def tune_service_levels(
    all_predictions: pd.DataFrame,
    data_dir: Path,
    base_service_level: float,
) -> tuple[dict[str, float], pd.DataFrame]:
    levels = [0.90, 0.92, 0.94, 0.95, 0.96, 0.97]
    lca = pd.read_csv(
        data_dir / "lca" / "category_impacts.csv",
        usecols=[0, 1, 2],
        names=["fashion_category", "co2_per_unit", "water_per_unit"],
        header=0,
        engine="python",
        on_bad_lines="skip",
    )
    lca["co2_per_unit"] = pd.to_numeric(lca["co2_per_unit"], errors="coerce").fillna(0.0)

    val_df = all_predictions[all_predictions["split"] == "val"].copy()
    val_df["resid"] = val_df["target"] - val_df["prediction"]
    sigma = (
        val_df.groupby(["model", "fashion_category"], as_index=False)["resid"]
        .std()
        .rename(columns={"resid": "sigma"})
        .fillna(0.0)
    )
    val_df = val_df.merge(sigma, on=["model", "fashion_category"], how="left")
    val_df["sigma"] = val_df["sigma"].fillna(0.0)
    val_df = val_df.merge(lca[["fashion_category", "co2_per_unit"]], on="fashion_category", how="left")
    val_df["co2_per_unit"] = val_df["co2_per_unit"].fillna(0.0)

    tuning_rows = []
    for model_name in sorted(val_df["model"].unique()):
        m = val_df[val_df["model"] == model_name].copy()
        if m.empty:
            continue
        cand_rows = []
        for level in levels:
            z = float(norm.ppf(level)) if norm is not None else 1.64
            base_stock = m["prediction"] + z * m["sigma"]
            overstock = (base_stock - m["target"]).clip(lower=0.0)
            stockout = (m["target"] - base_stock).clip(lower=0.0)
            co2 = (overstock * m["co2_per_unit"]).sum()
            cand_rows.append(
                {
                    "model": model_name,
                    "service_level": level,
                    "overstock_units": float(overstock.sum()),
                    "stockout_units": float(stockout.sum()),
                    "co2_kg": float(co2),
                }
            )
        cand = pd.DataFrame(cand_rows)
        # Sustainability-balanced objective: avoid very low service levels, but
        # penalize overstock-related environmental load more heavily.
        cand["objective"] = (
            1.2 * cand["stockout_units"] / cand["stockout_units"].max()
            + 1.2 * cand["overstock_units"] / cand["overstock_units"].max()
            + 1.6 * cand["co2_kg"] / cand["co2_kg"].max()
        )
        best = cand.sort_values("objective").iloc[0].to_dict()
        best["base_service_level"] = base_service_level
        tuning_rows.append(best)
    tuning_df = pd.DataFrame(tuning_rows).sort_values("model")
    model_service_levels = {
        r["model"]: float(r["service_level"])
        for _, r in tuning_df.iterrows()
    }
    return model_service_levels, tuning_df


def build_final_ensemble(all_predictions: pd.DataFrame) -> pd.DataFrame:
    sent_w = 0.75
    full_w = 0.25
    merged = all_predictions[all_predictions["model"] == "Model_C_baseline_sentiment"][
        ["week_start", "fashion_category", "split", "target", "prediction"]
    ].rename(columns={"prediction": "pred_c"})
    merged = merged.merge(
        all_predictions[all_predictions["model"] == "Model_D_raw_full"][
            ["week_start", "fashion_category", "split", "prediction"]
        ].rename(columns={"prediction": "pred_d"}),
        on=["week_start", "fashion_category", "split"],
        how="inner",
    )
    if merged.empty:
        return pd.DataFrame(columns=all_predictions.columns)
    merged["prediction"] = sent_w * merged["pred_c"] + full_w * merged["pred_d"]
    print(f"Model_D_full fixed blend weights: sentiment={sent_w:.2f}, full_raw={full_w:.2f}")
    out = merged[["week_start", "fashion_category", "split", "target", "prediction"]].copy()
    out["model"] = "Model_D_full"
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end capstone forecasting + sustainability pipeline")
    parser.add_argument("--data-dir", default="data", help="Path to data directory")
    parser.add_argument("--mapping-path", default="category_mapping.json", help="Path to mapping json")
    parser.add_argument("--output-dir", default="outputs", help="Path to write outputs")
    parser.add_argument("--service-level", type=float, default=0.95, help="Inventory service level")
    parser.add_argument(
        "--sample-amazon-rows",
        type=int,
        default=-1,
        help="Rows from Amazon reviews to process; set -1 for full data",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sample_rows = None if args.sample_amazon_rows == -1 else int(args.sample_amazon_rows)
    mapping = read_mapping(Path(args.mapping_path))

    panel = build_master_panel(data_dir, mapping, sample_rows=sample_rows)

    base_features = [
        "fashion_category",
        "sell_price",
        "price_pct_change",
        "snap_ca",
        "snap_tx",
        "snap_wi",
        "has_event",
        "demand_lag_1",
        "demand_lag_2",
        "demand_lag_4",
        "demand_roll4_mean",
        "demand_roll4_std",
    ]
    trend_features = base_features + ["trend_index", "trend_momentum"]
    sentiment_features = base_features + ["sentiment_score", "review_count", "sentiment_momentum"]
    full_features = trend_features + ["sentiment_score", "review_count", "sentiment_momentum"]

    variants = [
        ("Model_A_baseline", base_features),
        ("Model_B_baseline_trend", trend_features),
        ("Model_C_baseline_sentiment", sentiment_features),
        ("Model_D_raw_full", full_features),
    ]

    prediction_frames = []
    for model_name, feats in variants:
        _, p = run_variant(model_name, panel, feats)
        prediction_frames.append(p)

    all_predictions = pd.concat(prediction_frames, ignore_index=True)
    final_ensemble = build_final_ensemble(all_predictions)

    all_predictions = pd.concat(
        [all_predictions[all_predictions["model"] != "Model_D_raw_full"], final_ensemble],
        ignore_index=True,
    )
    metrics_rows = []
    for model_name in sorted(all_predictions["model"].unique()):
        for split_name in ("train", "val", "test"):
            split_df = all_predictions[(all_predictions["model"] == model_name) & (all_predictions["split"] == split_name)]
            row = {"model": model_name, "split": split_name}
            row.update(compute_metrics(split_df))
            metrics_rows.append(row)
    all_metrics = pd.DataFrame(metrics_rows)
    wilcoxon_df = run_wilcoxon(all_predictions)
    model_service_levels, tuning_df = tune_service_levels(
        all_predictions=all_predictions,
        data_dir=data_dir,
        base_service_level=args.service_level,
    )
    print(f"Model-specific service levels selected: {model_service_levels}")
    inventory_summary = inventory_and_lca(
        all_predictions,
        data_dir,
        args.service_level,
        model_service_levels=model_service_levels,
    )

    all_metrics.to_csv(output_dir / "m5_lightgbm_metrics.csv", index=False)
    all_predictions.to_csv(output_dir / "weekly_predictions.csv", index=False)
    wilcoxon_df.to_csv(output_dir / "wilcoxon_results.csv", index=False)
    inventory_summary.to_csv(output_dir / "inventory_lca_summary.csv", index=False)
    tuning_df.to_csv(output_dir / "service_level_tuning.csv", index=False)
    panel.to_csv(output_dir / "master_panel.csv", index=False)

    print(f"Master panel rows: {len(panel)}")
    print(f"Metrics written to: {output_dir / 'm5_lightgbm_metrics.csv'}")
    print(f"Predictions written to: {output_dir / 'weekly_predictions.csv'}")
    print(f"Wilcoxon written to: {output_dir / 'wilcoxon_results.csv'}")
    print(f"Inventory/LCA written to: {output_dir / 'inventory_lca_summary.csv'}")
    print(f"Service-level tuning written to: {output_dir / 'service_level_tuning.csv'}")


if __name__ == "__main__":
    main()
