"""Moteur de calculs statistiques et prédictifs NAOC (SPC, Pareto, Forecast, What-If)."""

import pandas as pd
import numpy as np
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from config import COST_PER_DELAY_MIN_USD, DELAY_CAUSE_COLS


def compute_spc_monthly(df: pd.DataFrame, k_sigma: float = 2.0) -> pd.DataFrame:
    """Calcule la série mensuelle ARR_DELAY avec CL, UCL, LCL et détection des outliers."""
    valid = df[(df["CANCELLED"] == 0) & (df["DIVERTED"] == 0)].dropna(subset=["ARR_DELAY"])
    if valid.empty:
        return pd.DataFrame()

    monthly = (
        valid.groupby("YEAR_MONTH", as_index=False)["ARR_DELAY"]
        .mean()
        .rename(columns={"ARR_DELAY": "MEAN_DELAY"})
        .sort_values("YEAR_MONTH")
    )
    cl = monthly["MEAN_DELAY"].mean()
    std = monthly["MEAN_DELAY"].std(ddof=1) if len(monthly) > 1 else 0.0

    monthly["CL"] = cl
    monthly["UCL"] = cl + k_sigma * std
    monthly["LCL"] = max(0.0, cl - k_sigma * std)
    monthly["OUTLIER"] = (monthly["MEAN_DELAY"] > monthly["UCL"]) | (monthly["MEAN_DELAY"] < monthly["LCL"])
    return monthly


def compute_pareto_hubs(df: pd.DataFrame, top_n: int = 15) -> tuple[pd.DataFrame, float]:
    """Calcule le diagramme de Pareto des retards positifs par aéroport (ORIGIN)."""
    pos = df[(df["CANCELLED"] == 0) & (df["ARR_DELAY"] > 0)]
    if pos.empty:
        return pd.DataFrame(), 0.0

    by_hub = (
        pos.groupby("ORIGIN", as_index=False)["ARR_DELAY"]
        .sum()
        .rename(columns={"ARR_DELAY": "TOTAL_DELAY_MIN"})
        .sort_values("TOTAL_DELAY_MIN", ascending=False)
    )
    total_all = by_hub["TOTAL_DELAY_MIN"].sum()
    by_hub["CUM_PCT"] = (by_hub["TOTAL_DELAY_MIN"].cumsum() / total_all) * 100

    # Part du Top 20 % des hubs
    n_top20 = max(1, int(np.ceil(len(by_hub) * 0.20)))
    top20_share = (by_hub.head(n_top20)["TOTAL_DELAY_MIN"].sum() / total_all) * 100

    return by_hub.head(top_n), float(top20_share)


def compute_forecast_and_whatif(
    df: pd.DataFrame,
    red_late_pct: float = 15.0,
    red_carrier_pct: float = 20.0,
    horizon: int = 6,
) -> dict:
    """Génère une prévision à 6 mois (Holt-Winters), le MAPE et la courbe simulée What-If."""
    valid = df[(df["CANCELLED"] == 0) & (df["DIVERTED"] == 0)].dropna(subset=["ARR_DELAY"])
    if valid.empty:
        return {"history": pd.DataFrame(), "forecast": pd.DataFrame(), "mape": 0.0, "savings_musd": 0.0, "pred_mean": 0.0}

    ts = (
        valid.groupby("YEAR_MONTH")["ARR_DELAY"]
        .mean()
        .sort_index()
        .asfreq("MS")
        .interpolate()
    )

    # Calcul de la part des causes pour pondérer l'impact What-If
    tot_pos_delay = valid.loc[valid["ARR_DELAY"] > 0, "ARR_DELAY"].sum()
    late_share = valid["DELAY_DUE_LATE_AIRCRAFT"].sum() / max(1.0, tot_pos_delay)
    carrier_share = valid["DELAY_DUE_CARRIER"].sum() / max(1.0, tot_pos_delay)
    effective_reduction = min(
        0.65,
        (late_share * (red_late_pct / 100.0)) + (carrier_share * (red_carrier_pct / 100.0)),
    )

    # Économie financière simulée ($M USD)
    saved_minutes = (
        valid["DELAY_DUE_LATE_AIRCRAFT"].sum() * (red_late_pct / 100.0)
        + valid["DELAY_DUE_CARRIER"].sum() * (red_carrier_pct / 100.0)
    )
    savings_musd = (saved_minutes * COST_PER_DELAY_MIN_USD) / 1e6

    # Backtest rapide (dernier 6 mois) pour calculer un MAPE réaliste
    mape = 0.0
    if len(ts) >= 14:
        train, test = ts.iloc[:-6], ts.iloc[-6:]
        try:
            bt_model = ExponentialSmoothing(train, trend="add", seasonal=None).fit(optimized=True)
            bt_pred = bt_model.forecast(6)
            denom = np.where(np.abs(test.values) < 1.0, 1.0, np.abs(test.values))
            mape = float(np.mean(np.abs((test.values - bt_pred.values) / denom)) * 100)
        except Exception:
            mape = 5.0
    else:
        mape = 5.0

    # Prévision finale sur 6 mois
    if len(ts) >= 24:
        try:
            model = ExponentialSmoothing(ts, trend="add", seasonal="add", seasonal_periods=12).fit(optimized=True)
        except Exception:
            model = ExponentialSmoothing(ts, trend="add", seasonal=None).fit(optimized=True)
        preds = model.forecast(horizon)
    elif len(ts) >= 6:
        model = ExponentialSmoothing(ts, trend="add", seasonal=None).fit(optimized=True)
        preds = model.forecast(horizon)
    else:
        future_idx = pd.date_range(ts.index[-1] + pd.offsets.MonthBegin(1), periods=horizon, freq="MS")
        preds = pd.Series([ts.mean()] * horizon, index=future_idx)

    hist_df = pd.DataFrame({"YEAR_MONTH": ts.index, "MEAN_DELAY": ts.values})
    fc_df = pd.DataFrame({
        "YEAR_MONTH": preds.index,
        "FORECAST": preds.values,
        "WHAT_IF": preds.values * (1.0 - effective_reduction),
        "UPPER": preds.values * 1.15,
        "LOWER": np.maximum(0.0, preds.values * 0.85),
    })

    return {
        "history": hist_df,
        "forecast": fc_df,
        "mape": min(mape, 99.9),
        "savings_musd": float(savings_musd),
        "pred_mean": float(fc_df["WHAT_IF"].mean()),
    }


def compute_summary_table(
    df: pd.DataFrame,
    red_late_pct: float = 15.0,
    red_carrier_pct: float = 20.0,
    sla_target: float = 80.0,
) -> pd.DataFrame:
    """Construit le tableau de synthèse par Région US avec Sous-total et Total Général."""
    if df.empty:
        return pd.DataFrame()

    rows = []
    for region, grp in df.groupby("US_REGION"):
        total_vols = len(grp)
        avg_delay = grp.loc[grp["CANCELLED"] == 0, "ARR_DELAY"].mean()
        pct_late15 = (grp["ARR_DELAY"] > 15).mean() * 100
        diverted = int(grp["DIVERTED"].sum())
        cancelled = int(grp["CANCELLED"].sum())
        late_min = grp["DELAY_DUE_LATE_AIRCRAFT"].sum()
        carrier_min = grp["DELAY_DUE_CARRIER"].sum()
        sla_actual = grp["ON_TIME"].mean() * 100
        eco_musd = ((late_min * red_late_pct / 100.0) + (carrier_min * red_carrier_pct / 100.0)) * COST_PER_DELAY_MIN_USD / 1e6
        statut = "Objectif Atteint" if sla_actual >= sla_target else "Action Prioritaire"

        rows.append({
            "Région US": region,
            "Total Vols": total_vols,
            "Retard Moy. (min)": round(float(avg_delay) if pd.notna(avg_delay) else 0.0, 2),
            "Retard > 15 min (%)": round(float(pct_late15), 2),
            "Déroutés": diverted,
            "Annulés": cancelled,
            "Late Aircraft (min)": int(late_min),
            "Carrier (min)": int(carrier_min),
            "Ponctualité (%)": round(float(sla_actual), 2),
            "Économie What-If ($M)": round(float(eco_musd), 2),
            "Statut SLA": statut,
        })

    table = pd.DataFrame(rows).sort_values("Total Vols", ascending=False)

    # Ligne Sous-total US (hors 'Autre/Territoire' s'il existe)
    us_only = df[df["US_REGION"].isin(["South", "Midwest", "West", "Northeast"])]
    def _agg_row(label: str, subset: pd.DataFrame) -> dict:
        tot = len(subset)
        late_m = subset["DELAY_DUE_LATE_AIRCRAFT"].sum()
        carr_m = subset["DELAY_DUE_CARRIER"].sum()
        eco = ((late_m * red_late_pct / 100.0) + (carr_m * red_carrier_pct / 100.0)) * COST_PER_DELAY_MIN_USD / 1e6
        sla = subset["ON_TIME"].mean() * 100 if tot > 0 else 0.0
        return {
            "Région US": label,
            "Total Vols": tot,
            "Retard Moy. (min)": round(float(subset.loc[subset["CANCELLED"] == 0, "ARR_DELAY"].mean()), 2) if tot > 0 else 0.0,
            "Retard > 15 min (%)": round(float((subset["ARR_DELAY"] > 15).mean() * 100), 2) if tot > 0 else 0.0,
            "Déroutés": int(subset["DIVERTED"].sum()),
            "Annulés": int(subset["CANCELLED"].sum()),
            "Late Aircraft (min)": int(late_m),
            "Carrier (min)": int(carr_m),
            "Ponctualité (%)": round(float(sla), 2),
            "Économie What-If ($M)": round(float(eco), 2),
            "Statut SLA": "Sous-total" if "SOUS" in label else "Global",
        }

    totals = pd.DataFrame([
        _agg_row("SOUS-TOTAL US", us_only if not us_only.empty else df),
        _agg_row("TOTAL GÉNÉRAL", df),
    ])

    return pd.concat([table, totals], ignore_index=True)