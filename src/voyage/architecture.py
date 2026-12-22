"""MLOps architecture diagram for Voyage Analytics (Matplotlib, no external assets).

Solid boxes were run. Dashed boxes are complete files that were checked
statically and have not been run (docs/MLOPS_WORKFLOW.md).
"""
from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from . import plotting


def draw_architecture():
    """Return a Matplotlib figure showing the end-to-end MLOps architecture."""
    fig, ax = plt.subplots(figsize=(13.6, 7.0))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 68)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, dashed=False):
        ax.add_patch(
            FancyBboxPatch(
                (x, y), w, h,
                boxstyle="round,pad=0.35,rounding_size=1.0",
                facecolor=fc, edgecolor=ec, lw=1.6,
                linestyle=(0, (4, 2.5)) if dashed else "solid",
            )
        )
        ax.text(x + w / 2, y + h - 2.0, title, ha="center", va="top", fontsize=8.8, fontweight="bold", color=plotting.NAVY)
        ax.text(x + w / 2, y + (h - 4.0) / 2, body, ha="center", va="center", fontsize=7.4, color="#33404D", linespacing=1.5)

    def arrow(x1, y1, x2, y2, color=plotting.MUTED, lw=1.7, rad=0.0):
        ax.add_patch(
            FancyArrowPatch(
                (x1, y1), (x2, y2), arrowstyle="-|>", color=color, lw=lw,
                mutation_scale=12, connectionstyle=f"arc3,rad={rad}",
            )
        )

    for x, label, col in [
        (1.5, "DATA LAYER", plotting.TEAL),
        (26.5, "ML LAYER", plotting.CORAL),
        (52.5, "SERVING", plotting.AMBER),
        (78.5, "PLATFORM / OPS", plotting.PURPLE),
    ]:
        ax.text(x + 10, 64.2, label, fontsize=9.4, fontweight="bold", color=col)
        ax.plot([x, x + 20.5], [63.0, 63.0], color=col, lw=2.2, solid_capstyle="round")

    # ---- data layer
    box(1.5, 43.0, 21, 16.5, "Source data (3 CSV files)",
        """users.csv · 1,340
flights.csv · 271,888 legs
hotels.csv · 40,552 bookings
SHA-256 hashes + access date""", plotting.LIGHT_TEAL, plotting.TEAL)
    box(1.5, 25.0, 21, 15.5, "Data contracts",
        """row counts · 0 missing/dupes
100% travelCode/user linkage
490 deterministic price cells
total = days x price""", plotting.LIGHT_TEAL, plotting.TEAL)

    # ---- ML layer
    box(26.5, 46.0, 22.5, 14.0, "Flight price",
        """exact 490-cell price table
+ Ridge log-price fallback
(R2 0.869 cold route)""", plotting.LIGHT_CORAL, plotting.CORAL)
    box(26.5, 30.0, 22.5, 14.0, "Gender classifier",
        """char TF-IDF + logistic regression
56.0% holdout / 0.549 macro F1
(none = undisclosed)""", plotting.LIGHT_CORAL, plotting.CORAL)
    box(26.5, 14.0, 22.5, 14.0, "Hotel recommender",
        """history 0.50 + popularity 0.30
+ company 0.20 + company mask
Hit@3 39.9% vs 35.2% popularity""", plotting.LIGHT_CORAL, plotting.CORAL)
    box(26.5, 2.5, 22.5, 9.0, "MLflow tracking + registry",
        """6 runs · 2 registered versions
SQLite backend + artifacts""", plotting.LIGHT_CORAL, plotting.CORAL)

    # ---- serving
    box(52.5, 43.0, 22.0, 17.0, "Flask REST API",
        """Waitress WSGI · /health · /metadata
/predict/flight-price (+ /batch)
/predict/gender · /recommend/hotels
validation · request IDs · JSONL log""", plotting.LIGHT_AMBER, plotting.AMBER)
    box(52.5, 24.0, 22.0, 16.0, "Streamlit control room",
        """flight price + context chart
gender probabilities + caveat
hotel cards + monitoring tab
5 tabs · AppTest-verified""", plotting.LIGHT_AMBER, plotting.AMBER)
    box(52.5, 8.0, 22.0, 13.0, "Monitoring",
        """prediction log summary
PSI drift report
p50/p95 latency
promotion gates""", plotting.LIGHT_AMBER, plotting.AMBER)

    # ---- platform / ops (dashed = implemented + statically validated, not run live here)
    box(78.5, 46.0, 20.0, 13.5, "Airflow DAG",
        """ingest -> validate -> train
-> promote -> notify
daily 02:00 UTC""", plotting.LIGHT_NAVY, plotting.PURPLE, dashed=True)
    box(78.5, 31.5, 20.0, 13.5, "Jenkins CI/CD",
        """validate -> train -> test
-> build -> push -> deploy
-> smoke test""", plotting.LIGHT_NAVY, plotting.PURPLE, dashed=True)
    box(78.5, 17.0, 20.0, 13.5, "Docker",
        """multi-target image
api + streamlit
non-root · healthcheck""", plotting.LIGHT_NAVY, plotting.PURPLE, dashed=True)
    box(78.5, 2.0, 20.0, 13.5, "Kubernetes",
        """2-6 replicas · HPA on CPU
probes · read-only root FS
Kustomize""", plotting.LIGHT_NAVY, plotting.PURPLE, dashed=True)

    # ---- data -> ML
    arrow(22.8, 51.5, 26.0, 52.5, plotting.TEAL)
    arrow(22.8, 34.0, 26.0, 36.5, plotting.TEAL)
    arrow(22.8, 30.0, 26.0, 21.5, plotting.TEAL, rad=-0.08)

    # ---- ML -> serving
    arrow(49.3, 53.0, 52.2, 52.0, plotting.CORAL)
    arrow(49.3, 37.0, 52.2, 33.0, plotting.CORAL)
    arrow(49.3, 21.0, 52.2, 28.0, plotting.CORAL, rad=-0.06)

    # ---- serving internal
    arrow(63.5, 42.8, 63.5, 40.3, plotting.AMBER)
    arrow(63.5, 23.8, 63.5, 21.3, plotting.AMBER)

    # ---- ops chain + deploy
    arrow(88.5, 46.0, 88.5, 45.1, plotting.PURPLE)
    arrow(88.5, 31.5, 88.5, 30.6, plotting.PURPLE)
    arrow(88.5, 17.0, 88.5, 15.6, plotting.PURPLE)
    arrow(78.3, 38.0, 74.8, 49.0, plotting.PURPLE, rad=-0.12)

    # ---- feedback loop: monitoring / quality -> retrain
    ax.plot([63.5, 63.5, 50.2], [7.8, 5.0, 5.0], color=plotting.CORAL, ls="--", lw=1.5)
    arrow(51.8, 5.0, 49.7, 5.0, plotting.CORAL)
    ax.text(57.0, 6.0, "drift / quality trigger -> retrain", fontsize=7.4, color=plotting.CORAL, style="italic", ha="center")

    ax.text(50, 67.0, "Voyage Analytics MLOps architecture", ha="center", fontsize=13.5, fontweight="bold", color=plotting.NAVY)
    ax.text(50, 0.35, "Solid = executed and verified in this capstone  ·  Dashed = implemented and statically validated, not run yet", ha="center", fontsize=7.5, color=plotting.MUTED)
    return fig
