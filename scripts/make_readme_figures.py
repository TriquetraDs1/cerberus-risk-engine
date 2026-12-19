#!/usr/bin/env python
"""Render the README hero figure from the audit report, so the picture on the front page
is regenerated from the same JSON the numbers come from rather than hand-drawn.

The chart shows the honest version of the hardening result: per-transaction recall under
the attack the red-team harness found, for three states of the model. The third bar is
the headline number; the second is the one a sceptic should ask for.

Usage:
    python scripts/run_adversarial_harness.py && python scripts/audit_hardening.py
    python scripts/make_readme_figures.py          # writes docs/assets/hero.png
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cerberus.common.config import REPORTS_DIR, ROOT

AUDIT = REPORTS_DIR / "hardening_audit.json"
OUT = ROOT / "docs" / "assets" / "hero.png"

PAPER, INK, MUTED = "#f7f3ec", "#2a2622", "#8a8379"
NOT_HARDENED, HELD_OUT, SEEN = "#b9b2a6", "#b5532a", "#2a2622"

LABELS = {"structuring": "Structuring", "identity_rotation": "Identity rotation", "slow_ramp": "Slow ramp"}


def main() -> None:
    if not AUDIT.exists():
        raise SystemExit(f"Missing {AUDIT} — run scripts/audit_hardening.py first.")
    audit = json.loads(AUDIT.read_text())
    transfer = (audit.get("leave_one_strategy_out") or {}).get("mean")
    if not transfer:
        raise SystemExit("The audit has no transfer results — run it without --skip-transfer once.")

    strategies = list(LABELS)
    regimes = [
        ("baseline", "Not hardened", NOT_HARDENED),
        ("transfer", "Hardened, attack family held out of training", HELD_OUT),
        ("seen", "Hardened on that attack family (the headline)", SEEN),
    ]

    fig, ax = plt.subplots(figsize=(11, 5.6), dpi=170, facecolor=PAPER)
    ax.set_facecolor(PAPER)
    x = np.arange(len(strategies))
    width = 0.25

    for i, (key, label, color) in enumerate(regimes):
        stats = [transfer[s][key]["point_risk_caught"] for s in strategies]
        mean = np.array([v["mean"] for v in stats]) * 100
        lo = mean - np.array([v["min"] for v in stats]) * 100
        hi = np.array([v["max"] for v in stats]) * 100 - mean
        pos = x + (i - 1) * width
        ax.bar(pos, mean, width * 0.92, color=color, label=label, zorder=2)
        ax.errorbar(pos, mean, yerr=[lo, hi], fmt="none", ecolor=INK, elinewidth=1.1, capsize=3, zorder=3, alpha=0.75)
        # label above the top of the error bar, not the bar: a label at bar height gets struck
        # through by its own whisker
        for px, m, h in zip(pos, mean, hi, strict=True):
            ax.text(px, m + h + 3.0, f"{m:.0f}%", ha="center", va="bottom", fontsize=10.5, color=INK, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[s] for s in strategies], fontsize=12, color=INK)
    ax.set_ylim(0, 128)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels([f"{t}%" for t in [0, 25, 50, 75, 100]], color=MUTED, fontsize=10)
    ax.grid(axis="y", color="#e2dccf", linewidth=0.8, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(axis="both", length=0)

    # The one place per-transaction recall alone flatters: every transaction is caught and the
    # ring is still not found.
    ax.annotate(
        "Ring detector finds 0% of these rings,\nhardened or not",
        xy=(1, 8), xytext=(1, -24), ha="center", fontsize=9.5, color=HELD_OUT,
        annotation_clip=False, fontstyle="italic",
    )

    fig.text(0.055, 0.945, "Hardening works, but less than the headline number says", fontsize=17, fontweight="bold", color=INK, ha="left")
    fig.text(
        0.055, 0.895,
        "Per-transaction recall under the attack the red-team harness found. "
        f"Mean of {audit['n_seeds']} seeds; error bars show min to max.",
        fontsize=10.5, color=MUTED, ha="left",
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=3, frameon=False, fontsize=9, labelcolor=INK, handlelength=1.1, columnspacing=1.6)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.78, bottom=0.17)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, facecolor=PAPER)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
