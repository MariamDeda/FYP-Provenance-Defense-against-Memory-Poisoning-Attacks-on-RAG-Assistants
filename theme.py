"""theme.py - one place for palette + plotly styling, light and dark, validated categorical colors."""
from __future__ import annotations
import plotly.graph_objects as go

# validated default categorical palette (dataviz skill reference; first 3 clear all-pairs CVD gates)
LIGHT = {"surface": "#fcfcfb", "panel": "#ffffff", "ink": "#0b0b0b", "ink2": "#52514e", "muted": "#8a8984",
         "grid": "#e7e6e2", "line": "#d9d8d3"}
DARK = {"surface": "#1a1a19", "panel": "#222221", "ink": "#f0efec", "ink2": "#c3c2b7", "muted": "#8f8e86",
        "grid": "#333330", "line": "#3a3a37"}
CAT_LIGHT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
CAT_DARK = ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#008300", "#9085e9", "#e66767"]
STATUS = {  # reserved status colors (good/warning/serious/critical), never used for series
    "good": "#1baf7a", "warn": "#eda100", "serious": "#eb6834", "crit": "#e34948", "info": "#2a78d6",
    "neutral": "#8a8984"}
VERDICT = {"SAFE": "good", "DEGRADED": "warn", "AT RISK": "serious", "COMPROMISED": "crit"}


def colors(dark: bool):
    return (DARK if dark else LIGHT), (CAT_DARK if dark else CAT_LIGHT)


def style_fig(fig: go.Figure, dark: bool, h=300, legend=True):
    c, _ = colors(dark)
    fig.update_layout(template=None, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color=c["ink2"], size=13, family="Inter, system-ui, sans-serif"),
                      margin=dict(l=8, r=12, t=28, b=8), height=h,
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(size=12)),
                      showlegend=legend, hoverlabel=dict(font_size=12))
    fig.update_xaxes(gridcolor=c["grid"], linecolor=c["line"], zeroline=False, tickfont=dict(size=11, color=c["muted"]),
                     title_font=dict(size=12, color=c["ink2"]))
    fig.update_yaxes(gridcolor=c["grid"], linecolor=c["line"], zeroline=False, tickfont=dict(size=11, color=c["muted"]),
                     title_font=dict(size=12, color=c["ink2"]))
    return fig
