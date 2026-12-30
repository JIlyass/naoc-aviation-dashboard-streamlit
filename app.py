"""Application principale Streamlit — Dashboard 3 NAOC (Dynamique Horaire, Stabilité & Prévision)."""

import streamlit as st
import pandas as pd
from config import COLORS, FONT_FAMILY, SLA_TARGET_DEFAULT
from data_loader import load_data, apply_filters
from analytics import (
    compute_spc_monthly,
    compute_pareto_hubs,
    compute_forecast_and_whatif,
    compute_summary_table,
)
from charts import (
    plot_control_chart,
    plot_sankey,
    plot_pareto,
    plot_heatmap,
    plot_boxplot,
    plot_forecast,
)


def apply_clean_layout(
    fig,
    title: str,
    height: int = 400,
    show_legend: bool = True,
    legend_below: bool = False,
):
    legend_cfg = dict(
        orientation="h",
        yanchor="top" if legend_below else "bottom",
        y=-0.22 if legend_below else 1.02,
        xanchor="center",
        x=0.5,
        title_text="",
        font=dict(size=11),
    )
    fig.update_layout(
        title=dict(
            text=f"<b>{title}</b>",
            x=0.01,
            xanchor="left",
            y=0.96,
            font=dict(size=14, color="#1F2937"),
        ),
        height=height,
        showlegend=show_legend,
        legend=legend_cfg if show_legend else None,
        margin=dict(
            l=55,
            r=55,
            t=85 if (show_legend and not legend_below) else 55,
            b=85 if legend_below else 50,
        ),
        template="plotly_white",
        hovermode="x unified",
    )
    return fig


def style_summary_table(df_summary: pd.DataFrame):
    def highlight_rows(row):
        if row.get("Région US") in ["SOUS-TOTAL US", "TOTAL GÉNÉRAL"]:
            return ["background-color: #F3F4F6; font-weight: bold;"] * len(row)
        if row.get("Statut SLA") == "Objectif Atteint":
            return ["background-color: #ECFDF5;" if col == "Statut SLA" else "" for col in row.index]
        return [""] * len(row)

    format_map = {
        "Total Vols": "{:,.0f}".format,
        "Retard Moy. (min)": "{:.2f}".format,
        "Retard > 15 min (%)": "{:.2f}%".format,
        "Déroutés": "{:,.0f}".format,
        "Annulés": "{:,.0f}".format,
        "Late Aircraft (min)": "{:,.0f}".format,
        "Carrier (min)": "{:,.0f}".format,
        "Ponctualité (%)": "{:.2f}%".format,
        "Économie What-If ($M)": "${:.2f} M".format,
    }
    valid_formats = {col: fmt for col, fmt in format_map.items() if col in df_summary.columns}

    return (
        df_summary.style
        .apply(highlight_rows, axis=1)
        .format(valid_formats)
    )


# 1. Configuration de la page
st.set_page_config(
    page_title="NAOC — Dynamique Horaire, Stabilité & Prévision",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 2. Style CSS respectant Times New Roman 12pt, texte noir #000000 et palette NAOC
st.markdown(f"""
    <style>
        html, body, [class*="css"] {{
            font-family: {FONT_FAMILY};
            color: {COLORS["text"]};
        }}
        .kpi-card {{
            background-color: {COLORS["bg_card"]};
            border-top: 4px solid {COLORS["primary"]};
            border-radius: 6px;
            padding: 12px 14px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.08);
        }}
        .kpi-card.alert {{ border-top-color: {COLORS["alert"]}; }}
        .kpi-card.accent {{ border-top-color: {COLORS["accent"]}; }}
        .kpi-title {{
            font-size: 12px;
            color: {COLORS["dark"]};
            margin-bottom: 4px;
            font-weight: bold;
        }}
        .kpi-value {{
            font-size: 24px;
            font-weight: bold;
            color: {COLORS["text"]};
            margin: 0;
        }}
        .kpi-sub {{
            font-size: 11px;
            color: {COLORS["dark"]};
            margin-top: 2px;
        }}
        .header-box {{
            border-bottom: 2px solid {COLORS["primary"]};
            padding-bottom: 8px;
            margin-bottom: 16px;
        }}
    </style>
""", unsafe_allow_html=True)

# 3. Chargement des données
try:
    df_raw = load_data("Cleaned_Flights.csv")
except FileNotFoundError:
    st.error("Fichier `Cleaned_Flights.csv` introuvable. Place-le dans le même dossier que `app.py`.")
    st.stop()

# 4. Barre latérale — Simulateur What-If & Filtres
st.sidebar.markdown(f"<h2 style='color:{COLORS['primary']}; margin-bottom:0;'>NAOC Analytics</h2>", unsafe_allow_html=True)
st.sidebar.caption("Simulateur What-If & Filtres")
st.sidebar.divider()

k_sigma = st.sidebar.slider("Seuil Sigma (k) — Control Chart", 1.0, 4.0, 2.0, 0.25)
red_late = st.sidebar.slider("Réduction Late Aircraft (%)", 0, 100, 15, 5)
red_carrier = st.sidebar.slider("Réduction Carrier (%)", 0, 100, 20, 5)
sla_target = st.sidebar.slider("Objectif SLA Ponctualité (%)", 70.0, 95.0, SLA_TARGET_DEFAULT, 0.5)

st.sidebar.divider()
all_regions = sorted(df_raw["US_REGION"].unique().tolist())
sel_regions = st.sidebar.multiselect("Régions US (Origine)", all_regions, default=[])

all_airlines = sorted(df_raw["AIRLINE_CODE"].dropna().unique().tolist())
sel_airlines = st.sidebar.multiselect("Compagnies aériennes", all_airlines, default=[])

top_20_hubs = df_raw["ORIGIN"].value_counts().head(20).index.tolist()
sel_hubs = st.sidebar.multiselect("Aéroports Hubs (Top 20)", top_20_hubs, default=[])

min_date, max_date = df_raw["FL_DATE"].min().date(), df_raw["FL_DATE"].max().date()
date_range = st.sidebar.date_input("Période temporelle", value=(min_date, max_date), min_value=min_date, max_value=max_date)

st.sidebar.divider()
show_limits = st.sidebar.checkbox("Afficher les limites UCL / LCL", value=True)
include_minor = st.sidebar.checkbox("Inclure retards mineurs (< 15 min)", value=True)

# Application des filtres
df = apply_filters(df_raw, sel_regions, sel_airlines, sel_hubs, date_range, include_minor)
if df.empty:
    st.warning("Aucun vol ne correspond aux filtres sélectionnés. Élargis ta sélection.")
    st.stop()

# 5. Calculs métier
spc_df = compute_spc_monthly(df, k_sigma=k_sigma)
pareto_df, top20_share = compute_pareto_hubs(df, top_n=15)
fc_res = compute_forecast_and_whatif(df, red_late_pct=red_late, red_carrier_pct=red_carrier, horizon=6)
summary_df = compute_summary_table(df, red_late_pct=red_late, red_carrier_pct=red_carrier, sla_target=sla_target)

taxi_out_mean = df.loc[df["CANCELLED"] == 0, "TAXI_OUT"].mean()
n_vols = len(df)
on_time_rate = df["ON_TIME"].mean() * 100

# 6. En-tête du Dashboard
st.markdown(f"""
    <div class="header-box">
        <h1 style="margin:0; font-size:26px; color:{COLORS['text']};">
            NAOC — Dynamique Horaire, Stabilité & Prévision (2019–2023)
        </h1>
        <p style="margin:4px 0 0 0; font-size:13px; color:{COLORS['dark']};">
            Analyse de la congestion au sol (TAXI_OUT/IN), contrôle statistique (SPC), concentration Pareto et simulation What-If |
            <b>Vols analysés :</b> {n_vols:,} | <b>Ponctualité :</b> {on_time_rate:.2f} % (SLA : {sla_target:.1f} %)
        </p>
    </div>
""".replace(",", " "), unsafe_allow_html=True)

# 7. Ligne des 5 KPIs
k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    st.markdown(f"""<div class="kpi-card">
        <div class="kpi-title">Retard Prédit (What-If)</div>
        <div class="kpi-value">{fc_res['pred_mean']:.1f} min</div>
        <div class="kpi-sub">Moyenne 6 prochains mois</div>
    </div>""", unsafe_allow_html=True)
with k2:
    st.markdown(f"""<div class="kpi-card accent">
        <div class="kpi-title">TAXI_OUT Moyen</div>
        <div class="kpi-value">{taxi_out_mean:.1f} min</div>
        <div class="kpi-sub">Congestion roulage départ</div>
    </div>""", unsafe_allow_html=True)
with k3:
    st.markdown(f"""<div class="kpi-card alert">
        <div class="kpi-title">Erreur Modèle (MAPE)</div>
        <div class="kpi-value">{fc_res['mape']:.1f} %</div>
        <div class="kpi-sub">Sensible aux retards proches de 0</div>
    </div>""", unsafe_allow_html=True)
with k4:
    st.markdown(f"""<div class="kpi-card">
        <div class="kpi-title">Part Top 20 % Hubs</div>
        <div class="kpi-value">{top20_share:.1f} %</div>
        <div class="kpi-sub">Concentration Pareto retards</div>
    </div>""", unsafe_allow_html=True)
with k5:
    st.markdown(f"""<div class="kpi-card alert">
        <div class="kpi-title">Économie What-If</div>
        <div class="kpi-value">${fc_res['savings_musd']:.2f} M</div>
        <div class="kpi-sub">-{red_late}% Late / -{red_carrier}% Carrier</div>
    </div>""", unsafe_allow_html=True)

st.write("")

# 8. Grille des 6 graphiques
row1_col1, row1_col2 = st.columns(2)
with row1_col1:
    fig_xchart = plot_control_chart(spc_df, show_limits=show_limits)
    apply_clean_layout(
        fig_xchart,
        "Statistical Control Chart (X-Chart) — Stabilité de ARR_DELAY",
        height=390,
        show_legend=True,
    )
    st.plotly_chart(fig_xchart, use_container_width=True)
with row1_col2:
    fig_sankey = plot_sankey(df)
    apply_clean_layout(
        fig_sankey,
        "Diagramme de Sankey — Flux Région → Compagnie → Cause → Statut",
        height=420,
        show_legend=False,
    )
    st.plotly_chart(fig_sankey, use_container_width=True)

row2_col1, row2_col2 = st.columns(2)
with row2_col1:
    fig_pareto = plot_pareto(pareto_df)
    apply_clean_layout(
        fig_pareto,
        "Analyse de Pareto — Top Hubs concentrateurs de retards",
        height=390,
        show_legend=True,
    )
    st.plotly_chart(fig_pareto, use_container_width=True)
with row2_col2:
    fig_heat = plot_heatmap(df)
    apply_clean_layout(
        fig_heat,
        "Heatmap — Intensité des retards (Jour × Heure)",
        height=390,
        show_legend=False,
    )
    st.plotly_chart(fig_heat, use_container_width=True)
    st.caption(
        "Note : les pics entre 02h et 04h s'expliquent par un très faible volume de vols nocturnes "
        "(forte sensibilité aux retards isolés)."
    )

row3_col1, row3_col2 = st.columns(2)
with row3_col1:
    fig_box = plot_boxplot(df)
    apply_clean_layout(
        fig_box,
        "Box Plot — Dispersion de retard par compagnie (hors outliers extrêmes)",
        height=390,
        show_legend=False,
    )
    st.plotly_chart(fig_box, use_container_width=True)
with row3_col2:
    fig_hw = plot_forecast(fc_res, red_late, red_carrier)
    apply_clean_layout(
        fig_hw,
        "Prévision des Retards (Holt-Winters 6 mois) & Simulation What-If",
        height=390,
        show_legend=True,
    )
    st.plotly_chart(fig_hw, use_container_width=True)

# 9. Tableau de synthèse avec Sous-total et Total Général
st.subheader("Tableau de Synthèse Décisionnelle — Performance par Région & Économies What-If")
st.dataframe(style_summary_table(summary_df), use_container_width=True, hide_index=True)

# 10. Pied de page (Source & Période obligatoires)
st.caption(
    f"Source : U.S. DOT / BTS (Kaggle) | Période affichée : {date_range[0]} → {date_range[-1]} | "
    f"Outil : Python (Streamlit + Plotly) | Palette officielle NAOC"
)