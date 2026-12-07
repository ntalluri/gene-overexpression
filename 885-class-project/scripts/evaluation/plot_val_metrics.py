"""
Validation scores of the winning model per strain, one figure per metric.

Reads every metrics_*_val.tsv in --metrics-dir, keeps only the rows the run
marked selected (the setting val picked, so one row per strain), and reads the
val rows of baseline_scores_<split>.tsv for the strain one-hot baseline.

Two layouts, both circle for the random split and triangle for the smart one:

  --layout pooled  every strain on one axis, colored by strain against a 15
                   slot legend, x is the model, the baseline its own leftmost
                   column. Each strain also keeps a fixed horizontal position
                   inside every column, so a strain can be found by where it
                   sits as well as by its color.
  --layout strain  one small panel per strain, x is the model. The panel title
                   names the strain and the baseline is a dashed line.

The filename carries the run: metrics_<model>_<split>_<data>_val.tsv. Nothing
else is parsed, so a new model file is picked up without touching this script.

example command to run:

python -m scripts.evaluation.plot_val_metrics --layout pooled --metrics-dir results --out-dir results/figures
"""

import argparse
import math
import os
import re

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

METRICS_DIR = "results"
OUT_DIR = "results/figures"

STRAIN_COL = "strain"
BASELINE_MODEL = "baseline"

FILENAME = re.compile(
    r"^metrics_(?P<model>[a-z]+)_(?P<split>random|smart)_(?P<data>[a-z\-]+)_val\.tsv$")

# Fifteen categorical slots, assigned to strains in sorted order so a strain
# keeps its color across every figure. Ordered so neighbouring slots are the
# ones furthest apart: the worst adjacent pair is deutan dE 11.8 against a
# white surface, above the dE 8 target. Pairs further apart in the list are
# closer than that, which is why the layout also pins each strain to a fixed
# horizontal position inside every column.
STRAIN_COLORS = [
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac",
    "#008a17", "#6a4ce2", "#ec4647", "#0b5394", "#8c3b00",
    "#00a3b5", "#a8a800", "#b5179e", "#5c8a00", "#a64ca6",
]

# Used when color is carrying the split instead of the strain.
SPLIT_COLORS = {"random": "#257de0", "smart": "#f47230"}
SPLIT_MARKERS = {"random": "o", "smart": "^"}

# What the figures show. The keys stay as they are everywhere else, since they
# are what the filenames, the --split argument and the saved tables use.
SPLIT_LABELS = {"random": "random split",
                "smart": "protein sequence similarity split"}
MODEL_LABELS = {"forest": "random forest"}

TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"

# How far the two splits sit either side of their shared tick, and how wide the
# strains inside one split are fanned out.
SPLIT_OFFSET = 0.25
STRAIN_SPREAD = 0.17


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--metrics-dir", default=METRICS_DIR,
                        help="directory holding metrics_*_val.tsv and "
                             "baseline_scores_*.tsv")
    parser.add_argument("--out-dir", default=OUT_DIR)
    parser.add_argument("--layout", choices=["pooled", "strain"], default="pooled",
                        help="every strain on one axis, or one panel per strain")
    parser.add_argument("--metrics", nargs="+", default=["r2", "mse", "rmse"],
                        help="one figure per metric, named after the column")
    parser.add_argument("--data", nargs="+", default=None,
                        help="limit to one feature set, same words as the model "
                             "scripts take. Default plots every feature set found")
    parser.add_argument("--reference-r2", type=float, default=None,
                        help="draw a dotted line on the r2 figure, e.g. the 0.420 "
                             "from the variance decomposition")
    return parser.parse_args()


def load_winners(metrics_dir, data):
    """
    One row per strain per run: the setting val selected, tagged with the run.
    """
    wanted = "-".join(data) if data else None
    winners = []
    for filename in sorted(os.listdir(metrics_dir)):
        match = FILENAME.match(filename)
        if match is None or (wanted is not None and match["data"] != wanted):
            continue
        run = pd.read_csv(os.path.join(metrics_dir, filename), sep="\t")
        selected = run[run.selected].assign(**match.groupdict())
        assert selected[STRAIN_COL].is_unique, \
            f"{filename}: more than one selected row for a strain"
        winners.append(selected)

    assert winners, f"no metrics_*_val.tsv in {metrics_dir} matching {data}"
    return pd.concat(winners, ignore_index=True)


def load_baseline(metrics_dir):
    """
    The strain one-hot baseline on val, one row per strain per split.

    baselines.py writes its own column called split holding train/val/test,
    which is a different thing from the random/smart split the filename
    carries, so it is renamed to partition on the way in.

    Per strain the baseline predicts one constant, so its r2 is 0 by
    construction. It is informative on mse and rmse, where it is the strain's
    own variance, and flat at zero on r2.
    """
    baselines = []
    for split in SPLIT_MARKERS:
        path = os.path.join(metrics_dir, f"baseline_scores_{split}.tsv")
        if not os.path.exists(path):
            continue
        scores = pd.read_csv(path, sep="\t").rename(columns={"split": "partition"})
        baselines.append(scores[scores.partition == "val"]
                         .assign(split=split, model=BASELINE_MODEL,
                                 data="strain mean"))

    if not baselines:
        print("no baseline_scores_*.tsv found, drawing the models alone")
        return None
    return pd.concat(baselines, ignore_index=True)


def strain_positions(strains):
    """
    Color and horizontal offset for each strain, fixed across every column.
    """
    assert len(strains) <= len(STRAIN_COLORS), \
        f"{len(strains)} strains but only {len(STRAIN_COLORS)} colors defined"
    offsets = np.linspace(-STRAIN_SPREAD, STRAIN_SPREAD, len(strains))
    return ({strain: STRAIN_COLORS[number] for number, strain in enumerate(strains)},
            {strain: offsets[number] for number, strain in enumerate(strains)})


def group_label(model, data):
    """
    The two-line x tick label for one model and feature set.
    """
    return f"{MODEL_LABELS.get(model, model)}\n{data}"


def style_axes(axes):
    axes.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    axes.set_axisbelow(True)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color(TEXT_SECONDARY)
    axes.tick_params(colors=TEXT_SECONDARY)


def split_handles(colored_by_split):
    """
    Circle vs triangle for the split. Gray when color is carrying the strain.
    """
    return [Line2D([], [], linestyle="none", marker=SPLIT_MARKERS[split],
                   color=SPLIT_COLORS[split] if colored_by_split else TEXT_SECONDARY,
                   markeredgecolor="white", markersize=7, label=SPLIT_LABELS[split])
            for split in SPLIT_MARKERS]


def draw_pooled(scored, metric, reference):
    """
    Every strain on one axis, colored by strain. The baseline is a column like
    any other model.
    """
    groups = sorted(set(zip(scored.model, scored.data)))
    strains = sorted(scored[STRAIN_COL].unique())
    color_of, offset_of = strain_positions(strains)

    figure, axes = plt.subplots(figsize=(2.8 * len(groups) + 3.0, 5.0))

    for group_number, (model, data) in enumerate(groups):
        for split in SPLIT_MARKERS:
            rows = scored[(scored.model == model) & (scored.data == data)
                          & (scored.split == split)].sort_values(STRAIN_COL)
            if rows.empty:
                continue
            center = group_number + (SPLIT_OFFSET if split == "smart"
                                     else -SPLIT_OFFSET)
            axes.scatter(
                [center + offset_of[strain] for strain in rows[STRAIN_COL]],
                rows[metric], s=30, marker=SPLIT_MARKERS[split],
                color=[color_of[strain] for strain in rows[STRAIN_COL]],
                edgecolor="white", linewidth=0.7, zorder=3)
            # Gray, so it reads as the group mean rather than as a 16th strain.
            axes.hlines(rows[metric].mean(), center - STRAIN_SPREAD - 0.03,
                        center + STRAIN_SPREAD + 0.03, color=TEXT_SECONDARY,
                        linewidth=1.5, zorder=4)

    if metric == "r2":
        axes.axhline(0, color=TEXT_SECONDARY, linewidth=1, zorder=1)
        if reference is not None:
            axes.axhline(reference, color=TEXT_SECONDARY, linewidth=1,
                         linestyle=":", zorder=1)
            axes.annotate(f"reference r2 {reference:.3f}", (0.995, reference),
                          xycoords=("axes fraction", "data"), ha="right",
                          va="bottom", fontsize=8, color=TEXT_SECONDARY)

    axes.set_xticks(range(len(groups)))
    axes.set_xticklabels([group_label(model, data) for model, data in groups],
                         color=TEXT_PRIMARY)
    axes.set_xlim(-0.6, len(groups) - 0.4)
    axes.set_ylabel(f"validation {metric}", color=TEXT_PRIMARY)
    axes.set_title(f"Validation {metric} of the selected model, one dot per strain",
                   color=TEXT_PRIMARY, loc="left")
    style_axes(axes)

    # Two legends: the split above the axes, the strain colors down the right.
    axes.add_artist(axes.legend(handles=split_handles(False), frameon=False,
                                loc="lower right", bbox_to_anchor=(1, 1.0),
                                ncols=2, labelcolor=TEXT_PRIMARY))
    strain_handles = [Line2D([], [], linestyle="none", marker="o",
                             color=color_of[strain], markeredgecolor="white",
                             markersize=7, label=strain) for strain in strains]
    axes.legend(handles=strain_handles, frameon=False, loc="upper left",
                bbox_to_anchor=(1.01, 1.0), fontsize=8, labelspacing=0.45,
                labelcolor=TEXT_PRIMARY, title="strain",
                title_fontproperties={"size": 9, "weight": "bold"})
    figure.tight_layout()
    return figure


def draw_per_strain(scored, metric, reference):
    """
    One panel per strain, the baseline a dashed line inside its own panel.

    r2 shares a y axis across panels: it is already scaled by each strain's own
    variance, so the panels are comparable. mse and rmse are not, and the
    strain variances run wide enough that sharing would flatten half the grid.
    """
    models = scored[scored.model != BASELINE_MODEL]
    groups = sorted(set(zip(models.model, models.data)))
    strains = sorted(scored[STRAIN_COL].unique())
    columns = min(4, len(strains))
    rows_of_panels = math.ceil(len(strains) / columns)

    # sharex is off so every panel carries its own model labels, not just the
    # bottom row. The ticks are set explicitly below, so the panels still line
    # up the same way.
    figure, grid = plt.subplots(
        rows_of_panels, columns, sharex=False, sharey=(metric == "r2"),
        figsize=(1.0 * len(groups) * columns + 1.6, 2.9 * rows_of_panels + 1.0))
    panels = np.atleast_1d(grid).ravel()
    spread = np.random.default_rng(0)

    for panel, strain in zip(panels, strains):
        for group_number, (model, data) in enumerate(groups):
            for split in SPLIT_MARKERS:
                rows = models[(models[STRAIN_COL] == strain)
                              & (models.model == model) & (models.data == data)
                              & (models.split == split)]
                if rows.empty:
                    continue
                center = group_number + (0.18 if split == "smart" else -0.18)
                panel.scatter(center + spread.uniform(-0.07, 0.07, len(rows)),
                              rows[metric], s=36, color=SPLIT_COLORS[split],
                              marker=SPLIT_MARKERS[split], edgecolor="white",
                              linewidth=0.8, zorder=3)

        # One dashed line per split: the baseline is refit on each split's own
        # train rows and scored on its own val rows, so the two differ.
        for split in SPLIT_MARKERS:
            baseline = scored[(scored.model == BASELINE_MODEL)
                              & (scored[STRAIN_COL] == strain)
                              & (scored.split == split)]
            if not baseline.empty:
                panel.axhline(baseline[metric].iloc[0], color=SPLIT_COLORS[split],
                              linestyle="--", linewidth=1, zorder=1)

        if metric == "r2" and reference is not None:
            panel.axhline(reference, color=TEXT_SECONDARY, linestyle=":",
                          linewidth=1, zorder=1)

        panel.set_title(strain, color=TEXT_PRIMARY, fontsize=10)
        panel.set_xticks(range(len(groups)))
        panel.set_xticklabels([group_label(model, data) for model, data in groups],
                              fontsize=7, rotation=45, ha="right")
        panel.set_xlim(-0.6, len(groups) - 0.4)
        style_axes(panel)

    for panel in panels[len(strains):]:
        panel.set_visible(False)

    handles = split_handles(True) + [
        Line2D([], [], color=TEXT_SECONDARY, linestyle="--", linewidth=1,
               label="strain mean baseline")]
    figure.supylabel(f"validation {metric}", color=TEXT_PRIMARY)
    figure.suptitle(f"Validation {metric} of the selected model, one panel per strain",
                    color=TEXT_PRIMARY, x=0.01, ha="left")
    figure.legend(handles=handles, frameon=False, loc="upper right", ncols=3,
                  labelcolor=TEXT_PRIMARY)
    figure.tight_layout(rect=(0.01, 0, 1, 0.96))
    return figure


def main():
    args = parse_args()
    winners = load_winners(args.metrics_dir, args.data)
    baseline = load_baseline(args.metrics_dir)
    scored = (winners if baseline is None
              else pd.concat([winners, baseline], ignore_index=True))

    print(f"{len(winners)} winning rows across "
          f"{winners.groupby(['model', 'split', 'data']).ngroups} runs", flush=True)

    draw = draw_pooled if args.layout == "pooled" else draw_per_strain
    os.makedirs(args.out_dir, exist_ok=True)
    for metric in args.metrics:
        assert metric in scored.columns, f"no {metric} column in the metrics files"
        figure = draw(scored, metric, args.reference_r2)
        path = f"{args.out_dir}/val_{metric}_{args.layout}.png"
        figure.savefig(path, dpi=200)
        plt.close(figure)
        print(f"wrote {path}")

    # The numbers behind the dots, so the figures are readable without color.
    table = scored[["model", "data", "split", STRAIN_COL] + args.metrics]
    table.sort_values(["model", "data", "split", STRAIN_COL]).to_csv(
        f"{args.out_dir}/val_winners.tsv", sep="\t", index=False)
    print(f"wrote {args.out_dir}/val_winners.tsv")

    print()
    print(scored.groupby(["model", "data", "split"])[args.metrics]
          .mean().round(4).to_string())


if __name__ == "__main__":
    main()