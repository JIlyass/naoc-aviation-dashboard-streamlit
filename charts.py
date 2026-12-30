"""Fonctions de génération des 6 graphiques Plotly pour le Dashboard 3 (NAOC)."""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
from config import COLORS, DAY_ORDER, DAY_LABELS_FR, apply_naoc_layout


def plot_control_chart(spc_df: pd.DataFrame, show_limits: bool = True) -> go.Figure:
    """1. Control Chart obligatoire (X-Chart mensuel de ARR_DELAY avec CL, UCL, LCL)."""
    fig = go.Figure()
    if spc_df.empty:
        return apply_naoc_layout(fig, "Control Chart (SPC) — Aucune donnée")

    # Courbe mensuelle observée
    fig.add_trace(go.Scatter(
        x=spc_df["YEAR_MONTH"], y=spc_df["MEAN_DELAY"],
        mode="lines+markers", name="Retard moy. (min)",
        line=dict(color=COLORS["primary"], width=2.2),
        marker=dict(size=6, color=COLORS["primary"]),
    ))

    if show_limits:
        fig.add_trace(go.Scatter(
            x=spc_df["YEAR_MONTH"], y=spc_df["UCL"],
            mode="lines", name=f"UCL ({spc_df['UCL'].iloc[0]:.1f} min)",
            line=dict(color=COLORS["alert"], dash="dash", width=1.5),
        ))
        fig.add_trace(go.Scatter(
            x=spc_df["YEAR_MONTH"], y=spc_df["CL"],
            mode="lines", name=f"CL ({spc_df['CL'].iloc[0]:.1f} min)",
            line=dict(color=COLORS["neutral"], dash="dot", width=1.8),
        ))
        fig.add_trace(go.Scatter(
            x=spc_df["YEAR_MONTH"], y=spc_df["LCL"],
            mode="lines", name=f"LCL ({spc_df['LCL'].iloc[0]:.1f} min)",
            line=dict(color=COLORS["alert"], dash="dash", width=1.5),
        ))

        # Points hors contrôle (causes spéciales)
        outliers = spc_df[spc_df["OUTLIER"]]
        if not outliers.empty:
            fig.add_trace(go.Scatter(
                x=outliers["YEAR_MONTH"], y=outliers["MEAN_DELAY"],
                mode="markers", name="Hors contrôle (Outlier)",
                marker=dict(
                    color=COLORS["alert"],
                    size=10,
                    symbol="diamond",
                    line=dict(width=1, color=COLORS["dark"]),
                ),
            ))

    fig.update_yaxes(title_text="Retard moyen (min)")
    fig.update_xaxes(title_text="Mois")
    return apply_naoc_layout(fig, "Statistical Control Chart (X-Chart) — Stabilité de ARR_DELAY", height=390)


def plot_sankey(df: pd.DataFrame) -> go.Figure:
    """2. Diagramme de Sankey multi-étapes : Région -> Compagnie -> Cause -> Statut final."""
    fig = go.Figure()
    if df.empty:
        return apply_naoc_layout(fig, "Diagramme de Sankey — Aucune donnée")

    # Pour la lisibilité, garder le Top 5 des compagnies et regrouper le reste
    top_airlines = df["AIRLINE_CODE"].value_counts().head(5).index.tolist()
    work = df[["US_REGION", "AIRLINE_CODE", "MAIN_CAUSE", "STATUS"]].copy()
    work["AIRLINE_GRP"] = np.where(work["AIRLINE_CODE"].isin(top_airlines), work["AIRLINE_CODE"], "Autres")

    # Création des noeuds uniques par niveau
    nodes_r = sorted(work["US_REGION"].unique().tolist())
    nodes_a = sorted(work["AIRLINE_GRP"].unique().tolist())
    nodes_c = sorted(work["MAIN_CAUSE"].unique().tolist())
    nodes_s = sorted(work["STATUS"].unique().tolist())

    all_labels = nodes_r + nodes_a + nodes_c + nodes_s
    idx_r = {n: i for i, n in enumerate(nodes_r)}
    off_a = len(nodes_r)
    idx_a = {n: i + off_a for i, n in enumerate(nodes_a)}
    off_c = off_a + len(nodes_a)
    idx_c = {n: i + off_c for i, n in enumerate(nodes_c)}
    off_s = off_c + len(nodes_c)
    idx_s = {n: i + off_s for i, n in enumerate(nodes_s)}

    sources, targets, values = [], [], []
    # Région -> Compagnie
    for (r, a), v in work.groupby(["US_REGION", "AIRLINE_GRP"]).size().items():
        sources.append(idx_r[r]); targets.append(idx_a[a]); values.append(int(v))
    # Compagnie -> Cause
    for (a, c), v in work.groupby(["AIRLINE_GRP", "MAIN_CAUSE"]).size().items():
        sources.append(idx_a[a]); targets.append(idx_c[c]); values.append(int(v))
    # Cause -> Statut
    for (c, s), v in work.groupby(["MAIN_CAUSE", "STATUS"]).size().items():
        sources.append(idx_c[c]); targets.append(idx_s[s]); values.append(int(v))

    node_colors = (
        [COLORS["primary"]] * len(nodes_r)
        + [COLORS["dark"]] * len(nodes_a)
        + [COLORS["accent"]] * len(nodes_c)
        + [COLORS["alert"] if s in ("Annulé", "Dérouté", "Retard > 15 min") else COLORS["neutral"] for s in nodes_s]
    )

    fig = go.Figure(data=[go.Sankey(
        node=dict(
            pad=20,
            thickness=18,
            line=dict(color="white", width=0.8),
            label=all_labels,
            color=node_colors,
        ),
        link=dict(
            source=sources,
            target=targets,
            value=values,
            color="rgba(186, 176, 172, 0.35)",
        ),
        textfont=dict(size=11, color="#111827"),
    )])
    return apply_naoc_layout(fig, "Diagramme de Sankey — Flux Région → Compagnie → Cause → Statut", height=420)


def plot_pareto(pareto_df: pd.DataFrame) -> go.Figure:
    """3. Diagramme de Pareto 80/20 des minutes de retard par aéroport hub (ORIGIN)."""
    fig = go.Figure()
    if pareto_df.empty:
        return apply_naoc_layout(fig, "Analyse de Pareto — Aucune donnée")

    fig.add_trace(go.Bar(
        x=pareto_df["ORIGIN"], y=pareto_df["TOTAL_DELAY_MIN"],
        name="Minutes de retard", marker_color=COLORS["primary"],
    ))
    fig.add_trace(go.Scatter(
        x=pareto_df["ORIGIN"], y=pareto_df["CUM_PCT"],
        name="% Cumulé", mode="lines+markers",
        line=dict(color=COLORS["alert"], width=2),
        yaxis="y2",
    ))

    fig.update_layout(
        yaxis=dict(
            title="Minutes cumulées de retard",
            rangemode="tozero",
        ),
        yaxis2=dict(
            title="% cumulé",
            overlaying="y",
            side="right",
            range=[0, 100],
            tickvals=[0, 20, 40, 60, 80, 100],
            ticktext=["0%", "20%", "40%", "60%", "80%", "100%"],
            showgrid=False,
        ),
    )
    fig.add_hline(y=80, yref="y2", line_dash="dot", line_color=COLORS["accent"], annotation_text="Seuil 80%")
    return apply_naoc_layout(fig, "Analyse de Pareto — Top Hubs concentrateurs de retards", height=390)


def plot_heatmap(df: pd.DataFrame) -> go.Figure:
    """4. Heatmap Jour de la semaine x Heure de départ (retard moyen à l'arrivée)."""
    fig = go.Figure()
    valid = df[(df["CANCELLED"] == 0) & (df["DIVERTED"] == 0)].dropna(subset=["ARR_DELAY", "DEP_HOUR", "DAY_NAME"])
    if valid.empty:
        return apply_naoc_layout(fig, "Heatmap Jour × Heure — Aucune donnée")

    piv = valid.pivot_table(index="DAY_NAME", columns="DEP_HOUR", values="ARR_DELAY", aggfunc="mean")
    existing_days = [d for d in DAY_ORDER if d in piv.index]
    piv = piv.reindex(existing_days)
    y_labels = [DAY_LABELS_FR.get(d, d) for d in existing_days]
    x_labels = [f"{int(h):02d}h" for h in piv.columns]

    fig.add_trace(go.Heatmap(
        z=piv.values,
        x=x_labels,
        y=y_labels,
        colorscale=[[0.0, "#EFEFEF"], [0.45, COLORS["neutral"]], [0.75, COLORS["accent"]], [1.0, COLORS["alert"]]],
        colorbar=dict(title="Retard (min)"),
        hovertemplate="<b>%{y} — %{x}</b><br>Retard moyen : %{z:.1f} min<extra></extra>",
    ))
    fig.update_xaxes(title_text="Heure de départ prévue")
    fig.update_yaxes(title_text="Jour", autorange="reversed")
    return apply_naoc_layout(fig, "Heatmap — Intensité des retards (Jour × Heure)", height=390)


def plot_boxplot(df: pd.DataFrame) -> go.Figure:
    """5. Box Plot de dispersion de ARR_DELAY par compagnie (Top 8, focus lisible sur les boîtes)."""
    fig = go.Figure()
    valid = df[(df["CANCELLED"] == 0) & (df["DIVERTED"] == 0)].dropna(subset=["ARR_DELAY"])
    if valid.empty:
        return apply_naoc_layout(fig, "Box Plot — Aucune donnée")

    top_airlines = valid["AIRLINE_CODE"].value_counts().head(8).index.tolist()
    sub = valid[valid["AIRLINE_CODE"].isin(top_airlines)]

    for airline in top_airlines:
        vals = sub.loc[sub["AIRLINE_CODE"] == airline, "ARR_DELAY"]
        fig.add_trace(go.Box(
            y=vals,
            name=airline,
            marker_color=COLORS["primary"],
            line=dict(color=COLORS["dark"], width=1.5),
            boxpoints=False,
            boxmean=True,
            showlegend=False,
        ))

    fig.update_yaxes(
        title_text="Retard à l'arrivée (min)",
        range=[-35, 65],
        zeroline=True,
        zerolinecolor="#9CA3AF",
        zerolinewidth=1,
    )
    fig.update_xaxes(title_text="Compagnie aérienne")
    return apply_naoc_layout(
        fig,
        "Box Plot — Dispersion de retard par compagnie (hors outliers extrêmes)",
        height=390,
    )


def plot_forecast(fc_result: dict, red_late: float, red_carrier: float) -> go.Figure:
    """6. Série historique 2019-2023 + Prévision 6 mois (Holt-Winters) & Scénario What-If."""
    fig = go.Figure()
    hist = fc_result["history"]
    fc = fc_result["forecast"]
    if hist.empty or fc.empty:
        return apply_naoc_layout(fig, "Prévision 6 mois — Aucune donnée")

    # Historique
    fig.add_trace(go.Scatter(
        x=hist["YEAR_MONTH"], y=hist["MEAN_DELAY"],
        mode="lines", name="Historique",
        line=dict(color=COLORS["primary"], width=2.2),
    ))

    # Bande de confiance prévisionnelle
    fig.add_trace(go.Scatter(
        x=pd.concat([fc["YEAR_MONTH"], fc["YEAR_MONTH"][::-1]]),
        y=pd.concat([fc["UPPER"], fc["LOWER"][::-1]]),
        fill="toself", fillcolor="rgba(78, 121, 167, 0.15)",
        line=dict(color="rgba(255,255,255,0)"),
        name="Intervalle prévisionnel", hoverinfo="skip",
    ))

    # Prévision Baseline
    fig.add_trace(go.Scatter(
        x=fc["YEAR_MONTH"], y=fc["FORECAST"],
        mode="lines+markers", name="Prévision baseline (6 mois)",
        line=dict(color=COLORS["dark"], dash="dash", width=2),
    ))

    # Scénario What-If
    fig.add_trace(go.Scatter(
        x=fc["YEAR_MONTH"], y=fc["WHAT_IF"],
        mode="lines+markers", name=f"What-If (-{red_late:.0f}% Late, -{red_carrier:.0f}% Carrier)",
        line=dict(color=COLORS["accent"], width=2.5),
    ))

    fig.update_yaxes(title_text="Retard moyen (min)")
    fig.update_xaxes(title_text="Date")
    return apply_naoc_layout(fig, "Prévision des Retards (Holt-Winters 6 mois) & Simulation What-If", height=390)