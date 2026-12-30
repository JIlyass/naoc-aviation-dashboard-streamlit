"""Configuration globale et charte graphique du dashboard NAOC."""

# Palette officielle NAOC (Preferences.tps)
COLORS = {
    "primary": "#4E79A7",   # Bleu acier (barres, courbe historique, en-têtes)
    "alert": "#E15759",     # Rouge corail (UCL/LCL, outliers SPC, alertes)
    "accent": "#F28E2B",    # Orange (What-If, Late Aircraft, avertissements)
    "neutral": "#BAB0AC",   # Gris chaud (CL, grilles, éléments secondaires)
    "dark": "#333333",      # Gris anthracite (bordures, textes secondaires)
    "text": "#000000",      # Noir strict exigé par le cours
    "bg_card": "#F8F9FA",   # Fond clair discret pour les cartes KPI
}

FONT_FAMILY = "Times New Roman, serif"
SLA_TARGET_DEFAULT = 80.0
COST_PER_DELAY_MIN_USD = 74.0  # Coût opérationnel moyen estimé / min de retard

# Ordre logique des jours de la semaine
DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
DAY_LABELS_FR = {
    "Monday": "Lun", "Tuesday": "Mar", "Wednesday": "Mer",
    "Thursday": "Jeu", "Friday": "Ven", "Saturday": "Sam", "Sunday": "Dim"
}

# Mapping officiel des États US (codes postaux) vers les 4 régions US
US_REGIONS_MAP = {
    # Northeast
    "CT": "Northeast", "ME": "Northeast", "MA": "Northeast", "NH": "Northeast",
    "RI": "Northeast", "VT": "Northeast", "NJ": "Northeast", "NY": "Northeast", "PA": "Northeast",
    # Midwest
    "IL": "Midwest", "IN": "Midwest", "MI": "Midwest", "OH": "Midwest", "WI": "Midwest",
    "IA": "Midwest", "KS": "Midwest", "MN": "Midwest", "MO": "Midwest", "NE": "Midwest",
    "ND": "Midwest", "SD": "Midwest",
    # South
    "DE": "South", "FL": "South", "GA": "South", "MD": "South", "NC": "South",
    "SC": "South", "VA": "South", "DC": "South", "WV": "South", "AL": "South",
    "KY": "South", "MS": "South", "TN": "South", "AR": "South", "LA": "South",
    "OK": "South", "TX": "South",
    # West
    "AZ": "West", "CO": "West", "ID": "West", "MT": "West", "NV": "West",
    "NM": "West", "UT": "West", "WY": "West", "AK": "West", "CA": "West",
    "HI": "West", "OR": "West", "WA": "West",
}

DELAY_CAUSE_COLS = {
    "DELAY_DUE_LATE_AIRCRAFT": "Late Aircraft",
    "DELAY_DUE_CARRIER": "Carrier",
    "DELAY_DUE_NAS": "NAS",
    "DELAY_DUE_WEATHER": "Weather",
    "DELAY_DUE_SECURITY": "Security",
}

def apply_naoc_layout(fig, title: str, height: int = 380):
    """Applique la charte NAOC (Times New Roman, 12pt, noir) à une figure Plotly."""
    fig.update_layout(
        title=dict(
            text=f"<b>{title}</b>",
            font=dict(family=FONT_FAMILY, size=14, color=COLORS["text"]),
            x=0.0,
        ),
        font=dict(family=FONT_FAMILY, size=12, color=COLORS["text"]),
        paper_bgcolor="white",
        plot_bgcolor="white",
        height=height,
        margin=dict(l=40, r=30, t=50, b=40),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(family=FONT_FAMILY, size=11, color=COLORS["text"]),
        ),
    )
    fig.update_xaxes(showgrid=False, linecolor=COLORS["neutral"], tickfont=dict(color=COLORS["text"]))
    fig.update_yaxes(gridcolor="#EFEFEF", linecolor=COLORS["neutral"], tickfont=dict(color=COLORS["text"]))
    return fig