import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from catboost import CatBoostRegressor

from pomoshnik import MAX_HORIZON, build_features, build_row, load_clean_moscow

APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = APP_DIR / "artifacts"
DATA_PATH = APP_DIR / "data" / "moscow.csv"


# загрузка моделей catboost
@st.cache_resource
def load_model():
    meta = json.loads((MODEL_DIR / "meta.json").read_text(encoding="utf-8"))
    models = {}
    for h in range(1, MAX_HORIZON + 1):
        m = CatBoostRegressor()
        m.load_model(str(MODEL_DIR / f"h{h:02d}.cbm"))
        models[h] = m
    hist = load_clean_moscow(DATA_PATH)
    base = build_features(hist)
    return models, meta, hist, base


def plot_forecast(df, n_days):
    x = np.arange(len(df))
    bar_width = 0.5 if n_days <= 7 else 0.42
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.fill_between(x, df["band_lo"], df["band_hi"], color="#888888", alpha=0.18, label="±MAE на тесте (tavg)")
    ax.bar(
        x,
        df["tmax"] - df["tmin"],
        bottom=df["tmin"],
        width=bar_width,
        color="#c6dbef",
        edgecolor="#6baed6",
        label="Диапазон min–max",
    )
    ax.plot(x, df["tavg"], color="#222222", linewidth=2, marker="o", label="Средняя")
    ax.set_xticks(x)
    ax.set_xticklabels(df["day_label"])
    ax.set_xlabel("дата")
    ax.set_ylabel("°C")
    ax.set_title("Прогноз температуры в Москве")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


st.set_page_config(page_title="Москва: погода", layout="wide")
st.title("Прогноз погоды в Москве")

try:
    models, meta, hist, base = load_model()
except FileNotFoundError as exc:
    st.error(f"Нет файлов моделей ({exc}). Сначала прогони ноутбук.")
    st.stop()

last_date = pd.Timestamp(meta["last_date"])
n_days = st.selectbox("Горизонт прогноза (дней)", options=list(range(1, MAX_HORIZON + 1)), index=6)
horizon_mae = meta.get("tavg_mae_by_horizon", {})

if st.button("Построить прогноз"):
     #считаем прогноз, мапим в таблицу
    rows = []
    for h in range(1, n_days + 1):
        x_row = build_row(hist, base, h)[meta["feature_cols"]]
        pred = np.asarray(models[h].predict(x_row), dtype=float).reshape(-1)
        tavg = float(pred[0])
        err = float(horizon_mae[str(h)])
        rows.append(
            {
                "date": last_date + pd.Timedelta(days=h),
                "tavg": round(tavg, 1),
                "tmin": round(float(pred[1]), 1),
                "tmax": round(float(pred[2]), 1),
                "band_lo": round(tavg - err, 1),
                "band_hi": round(tavg + err, 1),
            }
        )

    df = pd.DataFrame(rows)
    df["day_label"] = df["date"].dt.strftime("%d.%m")
    df["date_full"] = df["date"].dt.strftime("%d.%m.%Y")

    st.write(f"архив по {last_date:%d.%m.%Y}. серая полоса показывает типовую ошибку ±mae на тесте.")

    #рисуем полосу ошибки
    plot_forecast(df, n_days)

    for start in range(0, len(df), 7):
        chunk = df.iloc[start : start + 7]
        cols = st.columns(len(chunk))
        for col, rec in zip(cols, chunk.itertuples(index=False)):
            with col:
                st.metric(rec.day_label, f"{rec.tavg:+.1f} °C")
                st.caption(f"мин {rec.tmin:+.1f} / макс {rec.tmax:+.1f}")
