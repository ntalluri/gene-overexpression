"""
The best run per strain, one panel per splitting strategy.

Reads the val_winners.tsv that plot_val_metrics.py writes and, within each
split separately, picks the row with the highest r2 for each strain.

Splitting by panel rather than ranking across both splits matters: the random
and similarity validation sets hold different genes with different target
spread, so a single ranking over both partly rewards whichever validation set
was easier for a strain. Inside one panel every bar is scored on the same genes.

Strains share a y order across the panels, sorted by their mean r2, so a strain
sits on the same row in both and can be read across.

The baseline is a candidate like any other run, so a strain whose features
carry nothing would show "strain mean" as its winner.

example command to run:

python -m scripts.evaluation.best_per_strain --winners results/figures/val_winners.tsv
python -m scripts.evaluation.best_per_strain --split random
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from matplotlib.patches import Patch

WINNERS = "results/figures/val_winners.tsv"
OUT_DIR = "results/figures"

STRAIN_COL = "strain"
BASELINE_MODEL = "baseline"

SPLIT_TITLES = {"random": "Random split",
                "smart": "Protein sequence similarity split"}
MODEL_LABELS = {"forest": "random forest"}

# Categorical slots 1 to 3 of the validated palette, which clear the all-pairs
# separation floors. A fourth winning run falls through to gray; every bar is
# also labelled with its run, so color is a convenience rather than the only
# way to tell them apart.
RUN_COLORS = ["#257de0", "#f47230", "#00b894"]
OTHER_COLOR = "#8a8a8a"

TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--winners", default=WINNERS,
                        help="val_winners.tsv from plot_val_metrics.py")
    parser.add_argument("--out-dir", default=OUT_DIR)
    parser.add_argument("--split", choices=["random", "smart"], default=None,
                        help="draw one split only. Default draws both side by side")
    return parser.parse_args()


def best_per_strain(winners, split):
    """
    The highest-r2 row for each strain inside one split, with that strain's
    baseline scores from the same split joined on.
    """
    inside = winners[winners.split == split]

    best = inside.loc[inside.groupby(STRAIN_COL).r2.idxmax()].copy()
    best["run"] = best.model.map(lambda m: MODEL_LABELS.get(m, m)) + " " + best.data

    baseline = (inside[inside.model == BASELINE_MODEL]
                [[STRAIN_COL, "r2", "mse", "rmse"]]
                .rename(columns={"r2": "baseline_r2", "mse": "baseline_mse",
                                 "rmse": "baseline_rmse"}))
    return best.merge(baseline, on=STRAIN_COL, how="left")


def draw(per_split, strain_order):
    """
    One panel per split, bars in a shared strain order so rows line up.
    """
    runs = sorted({run for best in per_split.values() for run in best.run})
    assert len(runs) <= len(RUN_COLORS) + 1, \
        f"{len(runs)} distinct winning runs, only {len(RUN_COLORS)} colors defined"
    color_of = {run: RUN_COLORS[number] if number < len(RUN_COLORS) else OTHER_COLOR
                for number, run in enumerate(runs)}

    widest = max(best.r2.max() for best in per_split.values())
    figure, panels = plt.subplots(
        1, len(per_split), sharey=True,
        figsize=(6.2 * len(per_split), 0.40 * len(strain_order) + 2.0))
    panels = [panels] if len(per_split) == 1 else list(panels)

    positions = range(len(strain_order))
    for panel, (split, best) in zip(panels, per_split.items()):
        rows = best.set_index(STRAIN_COL).reindex(strain_order)
        panel.barh(positions, rows.r2, height=0.62,
                   color=[color_of[run] for run in rows.run], zorder=3)
        for position, row in zip(positions, rows.itertuples()):
            panel.annotate(f"  {row.r2:.3f}   (rmse {row.rmse:.3f})",
                           (row.r2, position), va="center", fontsize=8,
                           color=TEXT_SECONDARY)

        # Labels on every panel, not just the left one, so a row can be read
        # without tracking back across the figure.
        panel.set_yticks(positions)
        panel.set_yticklabels(strain_order, fontsize=9, color=TEXT_PRIMARY)
        panel.tick_params(labelleft=True)

        panel.set_xlim(0, widest * 1.85)
        panel.set_title(SPLIT_TITLES.get(split, split), color=TEXT_PRIMARY,
                        loc="left", fontsize=11)
        panel.set_xlabel("validation R2", color=TEXT_PRIMARY)
        panel.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
        panel.set_axisbelow(True)
        for side in ("top", "right", "left"):
            panel.spines[side].set_visible(False)
        panel.spines["bottom"].set_color(TEXT_SECONDARY)
        panel.tick_params(colors=TEXT_SECONDARY)

    # sharey, so inverting one inverts them all.
    panels[0].invert_yaxis()

    figure.legend(handles=[Patch(facecolor=color_of[run], label=run)
                           for run in runs],
                  frameon=False, loc="upper right", ncols=len(runs), fontsize=8,
                  labelcolor=TEXT_PRIMARY)
    figure.suptitle("Validation R2 of the best model for each strain",
                    color=TEXT_PRIMARY, x=0.01, ha="left", fontsize=12)
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    return figure


def main():
    args = parse_args()
    winners = pd.read_csv(args.winners, sep="\t")
    splits = [args.split] if args.split else ["random", "smart"]
    per_split = {split: best_per_strain(winners, split) for split in splits}

    # Shared y order: a strain's mean r2 over the panels drawn, best at the top.
    mean_r2 = (pd.concat(per_split.values())
               .groupby(STRAIN_COL).r2.mean().sort_values(ascending=False))
    strain_order = list(mean_r2.index)

    os.makedirs(args.out_dir, exist_ok=True)
    tag = args.split or "by_split"
    columns = [STRAIN_COL, "split", "run", "r2", "mse", "rmse",
               "baseline_r2", "baseline_mse", "baseline_rmse"]
    table = pd.concat(per_split.values())[columns]
    table.to_csv(f"{args.out_dir}/best_per_strain_{tag}.tsv", sep="\t", index=False)

    figure = draw(per_split, strain_order)
    figure.savefig(f"{args.out_dir}/best_per_strain_{tag}.png", dpi=200)
    plt.close(figure)

    for split, best in per_split.items():
        print(f"=== {split}")
        print(best.sort_values("r2", ascending=False)[columns]
              .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        print("winning runs:", best.run.value_counts().to_dict(), "\n")

    print(f"wrote {args.out_dir}/best_per_strain_{tag}.tsv")
    print(f"wrote {args.out_dir}/best_per_strain_{tag}.png")


if __name__ == "__main__":
    main()