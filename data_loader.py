"""Chargement optimisé en cache et filtrage du dataset Cleaned_Flights.csv."""

import pandas as pd
import numpy as np
import streamlit as st
from config import US_REGIONS_MAP, DELAY_CAUSE_COLS

@st.cache_data(show_spinner="Chargement des données Cleaned_Flights.csv...")
def load_data(filepath: str = "Cleaned_Flights.csv") -> pd.DataFrame:
    df = pd.read_csv(filepath, low_memory=False)

    # Typage propre
    df["FL_DATE"] = pd.to_datetime(df["FL_DATE"], errors="coerce")
    if "YEAR" not in df.columns:
        df["YEAR"] = df["FL_DATE"].dt.year
    if "MONTH" not in df.columns:
        df["MONTH"] = df["FL_DATE"].dt.month
    if "DAY_NAME" not in df.columns:
        df["DAY_NAME"] = df["FL_DATE"].dt.day_name()
    if "DEP_HOUR" not in df.columns and "CRS_DEP_TIME" in df.columns:
        df["DEP_HOUR"] = (df["CRS_DEP_TIME"] // 100) % 24
    if "STATE" not in df.columns and "ORIGIN_CITY" in df.columns:
        df["STATE"] = df["ORIGIN_CITY"].astype(str).str.split(", ").str[-1]

    # Suppression explicite de FL_NUMBER (bruit analytique)
    if "FL_NUMBER" in df.columns:
        df = df.drop(columns=["FL_NUMBER"])

    # Région US à partir de l'État
    df["STATE"] = df["STATE"].astype(str).str.strip().str.upper()
    df["US_REGION"] = df["STATE"].map(US_REGIONS_MAP).fillna("Autre/Territoire")

    # Clé mensuelle pour les séries temporelles
    df["YEAR_MONTH"] = df["FL_DATE"].dt.to_period("M").dt.to_timestamp()

    # Sécurisation des colonnes de causes (0 si NaN)
    for col in DELAY_CAUSE_COLS.keys():
        if col not in df.columns:
            df[col] = 0.0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    # Sécurisation des indicateurs clés
    for col in ["ARR_DELAY", "DEP_DELAY", "TAXI_OUT", "TAXI_IN", "CANCELLED", "DIVERTED"]:
        if col not in df.columns:
            df[col] = 0.0
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["CANCELLED"] = df["CANCELLED"].fillna(0).astype(int)
    df["DIVERTED"] = df["DIVERTED"].fillna(0).astype(int)

    if "ON_TIME" not in df.columns:
        df["ON_TIME"] = (
            (df["CANCELLED"] == 0) & (df["DIVERTED"] == 0) & (df["ARR_DELAY"] <= 15)
        ).astype(int)

    # Statut final pour le Sankey
    df["STATUS"] = np.select(
        [df["CANCELLED"] == 1, df["DIVERTED"] == 1, df["ARR_DELAY"] > 15],
        ["Annulé", "Dérouté", "Retard > 15 min"],
        default="À l'heure / Mineur",
    )

    # Cause principale dominante pour le Sankey
    cause_cols = list(DELAY_CAUSE_COLS.keys())
    cause_vals = df[cause_cols].values
    max_idx = np.argmax(cause_vals, axis=1)
    max_val = np.max(cause_vals, axis=1)
    labels = [DELAY_CAUSE_COLS[c] for c in cause_cols]
    df["MAIN_CAUSE"] = np.where(max_val > 0, [labels[i] for i in max_idx], "Aucune / Mineur")

    return df


def apply_filters(
    df: pd.DataFrame,
    regions: list,
    airlines: list,
    hubs: list,
    date_range: tuple,
    include_minor_delays: bool = True,
) -> pd.DataFrame:
    """Applique les filtres interactifs de la barre latérale."""
    mask = pd.Series(True, index=df.index)

    if regions:
        mask &= df["US_REGION"].isin(regions)
    if airlines:
        mask &= df["AIRLINE_CODE"].isin(airlines)
    if hubs:
        mask &= df["ORIGIN"].isin(hubs)
    if len(date_range) == 2:
        start, end = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
        mask &= (df["FL_DATE"] >= start) & (df["FL_DATE"] <= end)

    filtered = df[mask].copy()
    if not include_minor_delays:
        filtered = filtered[(filtered["ARR_DELAY"] >= 15) | (filtered["CANCELLED"] == 1) | (filtered["DIVERTED"] == 1)]
    return filtered