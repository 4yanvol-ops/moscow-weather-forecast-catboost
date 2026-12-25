import numpy as np
import pandas as pd

TARGET_COLS = ("tavg", "tmin", "tmax")
WEATHER_COLS = ("tavg", "tmin", "tmax", "wspd", "pres", "prcp")
MAX_HORIZON = 14


def load_clean_moscow(csv_path):
    df = pd.read_csv(csv_path, encoding="utf-8-sig", parse_dates=["date"])
    df = df.sort_values("date").dropna(axis=1, how="all").reset_index(drop=True)

    # режем пустые даты в конце, выгрузки
    last_idx = df[list(WEATHER_COLS)].dropna(how="all").last_valid_index()
    df = df.loc[:last_idx].set_index("date").asfreq("D").reset_index()

     #помечаем дни с реальными замерами, чтоб не учить на фейковых данных
    df["has_target_obs"] = df[list(TARGET_COLS)].notna().all(axis=1)

    #осадки нулем, остальное тянем вперед
    df["prcp"] = df["prcp"].fillna(0.0)
    fill_cols = ["tavg", "tmin", "tmax", "wspd", "pres"]
    df[fill_cols] = df[fill_cols].ffill()
    return df


def make_calendar(dates, prefix="cal"):
    doy = pd.to_datetime(dates).dt.dayofyear.to_numpy(dtype=float)
    out = {}
    for k in (1, 2):
        angle = 2.0 * np.pi * k * doy / 365.25
        out[f"{prefix}_sin_{k}"] = np.sin(angle)
        out[f"{prefix}_cos_{k}"] = np.cos(angle)
    return pd.DataFrame(out, index=dates.index)


def build_features(df):
      #лаги, скользящие, вся база
    feats = pd.DataFrame(index=df.index)

    for col in TARGET_COLS:
        feats[f"{col}_cur"] = df[col]
        for lag in (1, 2, 3, 7, 14, 21, 28):
            feats[f"{col}_lag_{lag}"] = df[col].shift(lag)
        for win in (7, 14, 30):
            feats[f"{col}_roll_mean_{win}"] = df[col].rolling(win).mean()
        feats[f"{col}_roll_std_7"] = df[col].rolling(7).std()

    feats["tavg_diff_1"] = df["tavg"].diff(1)
    feats["tavg_diff_7"] = df["tavg"].diff(7)
    feats["diurnal_range"] = df["tmax"] - df["tmin"]
    feats["diurnal_roll_7"] = feats["diurnal_range"].rolling(7).mean()

    for col in ("wspd", "pres", "prcp"):
        feats[f"{col}_cur"] = df[col]
        for lag in (1, 2, 3, 7):
            feats[f"{col}_lag_{lag}"] = df[col].shift(lag)

    feats["pres_roll_mean_7"] = df["pres"].rolling(7).mean()
    feats["wspd_roll_mean_7"] = df["wspd"].rolling(7).mean()
    feats["prcp_roll_sum_7"] = df["prcp"].rolling(7).sum()
    feats["pres_diff_1"] = df["pres"].diff(1)

    return pd.concat([feats, make_calendar(df["date"], prefix="cur")], axis=1)


def build_frame(df, base_features, horizon):
    target_dates = df["date"].shift(-horizon)
    target_has_obs = df["has_target_obs"].shift(-horizon, fill_value=False).astype(bool)
    future_cal = make_calendar(target_dates.fillna(df["date"]), prefix="tgt")
    future_cal.loc[target_dates.isna(), :] = np.nan

    x = pd.concat([base_features, future_cal], axis=1)
    y = df[list(TARGET_COLS)].shift(-horizon)
    y.columns = [f"{c}_target" for c in TARGET_COLS]

    valid = x.notna().all(axis=1) & y.notna().all(axis=1) & target_has_obs
    return x.loc[valid], y.loc[valid], target_dates.loc[valid]


def build_row(df, base_features, horizon):
    last_date = df["date"].iloc[-1]
    target_date = pd.Series([last_date + pd.Timedelta(days=horizon)], index=[base_features.index[-1]])
    future_cal = make_calendar(target_date, prefix="tgt")
    return pd.concat([base_features.iloc[[-1]], future_cal], axis=1)
