#!/usr/bin/env python
"""
Distribution of the validation predictions for each model.

Reads the prediction files already written by the model scripts:

    results/predictions_<model>_<split>_<data>_val.tsv.gz   (ridge.py, forest.py)
    results/baseline_predictions_<split>.tsv.gz             (baselines.py)

and reports, per strain, how wide the predicted scores are compared with the
measured scores. The baseline is one constant per strain, so it is drawn as a
vertical line rather than a distribution.

Writes, for each split, a table of spread statistics per strain and run:

    pred_spread_<split>.tsv

and one or more figures, each with one panel per strain, depending on --per:

    --per all     pred_distribution_<split>.png              every run overlaid
    --per model   pred_distribution_<split>_<model>.png      one per model type
    --per run     pred_distribution_<split>_<model>_<data>.png   one per run

Usage
-----
    python scripts/evaluation/plot_pred_distributions.py --results-dir results
    python scripts/evaluation/plot_pred_distributions.py --results-dir results --per model
    python scripts/evaluation/plot_pred_distributions.py --results-dir results --splits random
"""

import argparse
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

GENE_COL = "UID"
STRAIN_COL = "strain"

MODEL_LABELS = {"forest": "random forest"}

SPLIT_TITLES = {"random": "Random split",
                "smart": "Protein sequence similarity split"}

RUN_COLORS = ["#257de0", "#f47230", "#00b894", "#b5179e",
              "#f2a600", "#6a4ce2", "#008a17", "#ec4647"]

TRUE_COLOR = "#c8c8c8"
BASELINE_COLOR = "#000000"

FILE_PATTERN = re.compile(
    r"predictions_(?P<model>[^_]+)_(?P<split>[^_]+)_(?P<data>.+)_val\.tsv\.gz$")


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", default="results",
                        help="directory holding the prediction files")
    parser.add_argument("--out-dir", default=None,
                        help="where to write the figures and tables "
                             "(defaults to <results-dir>/prediction_distribution)")
    parser.add_argument("--splits", nargs="+", default=["random", "smart"],
                        choices=["random", "smart"])
    parser.add_argument("--per", choices=["all", "model", "run"], default="model",
                        help="one figure holding every run (all), one figure "
                             "per model type (model), or one figure per model "
                             "and feature set (run)")
    parser.add_argument("--bins", type=int, default=40,
                        help="histogram bins per panel")
    parser.add_argument("--ncols", type=int, default=5,
                        help="panel columns in the figure")
    return parser.parse_args()


def run_label(model, data):
    return f"{MODEL_LABELS.get(model, model)} {data}"


def load_runs(results_dir, split):
    """
    Long frame of validation predictions for every model run of one split.

    One row per gene, strain and run, with columns UID, strain, run, y_true
    and y_pred. The selection over alpha or param_id already happened inside
    ridge.py and forest.py, so each file holds the chosen model only.
    """
    frames = []
    for path in sorted(glob.glob(os.path.join(results_dir,
                                              "predictions_*_val.tsv.gz"))):
        match = FILE_PATTERN.search(os.path.basename(path))
        if match is None or match.group("split") != split:
            continue
        frame = pd.read_csv(path, sep="\t")
        missing = {GENE_COL, STRAIN_COL, "y_true", "y_pred"} - set(frame.columns)
        if missing:
            raise ValueError(f"{path} is missing columns {sorted(missing)}")
        frame["model"] = match.group("model")
        frame["data"] = match.group("data")
        frame["run"] = run_label(match.group("model"), match.group("data"))
        frames.append(frame[[GENE_COL, STRAIN_COL, "model", "data", "run",
                             "y_true", "y_pred"]])

    if not frames:
        raise SystemExit(
            f"no predictions_*_{split}_*_val.tsv.gz found in {results_dir}")
    return pd.concat(frames, ignore_index=True)


def load_baseline(results_dir, split):
    """
    The validation rows of the strain one-hot baseline, or None if absent.

    The column named split inside this file is the partition (train, val or
    test), not the splitting strategy; the strategy is in the file name.
    """
    path = os.path.join(results_dir, f"baseline_predictions_{split}.tsv.gz")
    if not os.path.exists(path):
        return None
    frame = pd.read_csv(path, sep="\t")
    if "split" in frame.columns:
        frame = frame[frame.split == "val"]
    return frame[[GENE_COL, STRAIN_COL, "y_true", "y_pred"]]


def spread_table(runs, baseline):
    """
    How far the predictions move away from a constant, per strain and run.

    sd_ratio is the standard deviation of the predictions over the standard
    deviation of the measured scores. A value near 0 means the run is close to
    returning one number for every gene, which is what the baseline does by
    construction. A value near 1 means the predictions are as spread out as the
    data, which does not by itself mean they are placed correctly.
    """
    def stats(frame):
        sd_true = frame.y_true.std(ddof=0)
        sd_pred = frame.y_pred.std(ddof=0)
        residual = frame.y_true - frame.y_pred
        return pd.Series({
            "n": len(frame),
            "mean_true": frame.y_true.mean(),
            "mean_pred": frame.y_pred.mean(),
            "sd_true": sd_true,
            "sd_pred": sd_pred,
            "sd_ratio": sd_pred / sd_true if sd_true else np.nan,
            "pred_min": frame.y_pred.min(),
            "pred_max": frame.y_pred.max(),
            "pred_range": frame.y_pred.max() - frame.y_pred.min(),
            "true_range": frame.y_true.max() - frame.y_true.min(),
            "rmse": np.sqrt((residual ** 2).mean()),
        })

    pieces = [runs.groupby([STRAIN_COL, "run"]).apply(stats, include_groups=False)
              .reset_index()]
    if baseline is not None:
        piece = (baseline.groupby(STRAIN_COL).apply(stats, include_groups=False)
                 .reset_index())
        piece.insert(1, "run", "baseline")
        pieces.append(piece)
    return (pd.concat(pieces, ignore_index=True)
            .astype({"n": int})
            .sort_values([STRAIN_COL, "run"], ignore_index=True))


def draw(runs, baseline, split, bins, ncols, colors, subtitle, out_path):
    strains = sorted(runs[STRAIN_COL].unique())
    run_names = sorted(runs.run.unique())

    nrows = int(np.ceil(len(strains) / ncols))
    figure, axes = plt.subplots(nrows, ncols, figsize=(3.4 * ncols, 2.7 * nrows),
                                sharex=False, sharey=False)
    axes = np.atleast_1d(axes).ravel()

    for panel, strain in zip(axes, strains):
        inside = runs[runs[STRAIN_COL] == strain]
        values = [inside.y_true.to_numpy(), inside.y_pred.to_numpy()]
        edges = np.linspace(min(v.min() for v in values),
                            max(v.max() for v in values), bins + 1)

        measured = inside.drop_duplicates(subset=[GENE_COL])
        panel.hist(measured.y_true, bins=edges, density=True,
                   color=TRUE_COLOR, label="OE fitness effect scores", zorder=1)

        for name in run_names:
            rows = inside[inside.run == name]
            if rows.empty:
                continue
            panel.hist(rows.y_pred, bins=edges, density=True, histtype="step",
                       linewidth=1.6, color=colors[name], label=name, zorder=2)

        if baseline is not None:
            constant = baseline[baseline[STRAIN_COL] == strain].y_pred
            if len(constant):
                panel.axvline(constant.iloc[0], color=BASELINE_COLOR,
                              linestyle="--", linewidth=1.2, label="baseline",
                              zorder=3)

        panel.set_title(strain, fontsize=10)
        panel.set_xlabel("fitness effect score", fontsize=8)
        panel.set_ylabel("density", fontsize=8)
        panel.tick_params(labelsize=8)
        for side in ("top", "right"):
            panel.spines[side].set_visible(False)

    for panel in axes[len(strains):]:
        panel.set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=min(len(labels), 6),
                  frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.01))
    figure.suptitle(
        f"{SPLIT_TITLES.get(split, split)}, {subtitle}: distribution of the "
        f"measured and predicted validation scores, one panel per strain",
        fontsize=12)
    figure.tight_layout(rect=(0, 0.04, 1, 0.96))
    figure.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def figure_groups(runs, per):
    """
    (file name stem, title fragment, subset of runs) for each figure to draw.
    """
    if per == "all":
        return [("", "all models", runs)]
    if per == "model":
        return [(f"_{model}", MODEL_LABELS.get(model, model),
                 runs[runs.model == model])
                for model in sorted(runs.model.unique())]
    return [(f"_{model}_{data}", run_label(model, data),
             runs[(runs.model == model) & (runs.data == data)])
            for model, data in sorted(runs[["model", "data"]]
                                      .drop_duplicates()
                                      .itertuples(index=False, name=None))]


def main():
    args = parse_args()
    out_dir = args.out_dir or os.path.join(args.results_dir,
                                           "prediction_distribution")
    os.makedirs(out_dir, exist_ok=True)

    for split in args.splits:
        runs = load_runs(args.results_dir, split)
        baseline = load_baseline(args.results_dir, split)

        # One color per run, fixed across every figure of this split, so the
        # same feature set keeps its color from one model type to the next.
        colors = {name: RUN_COLORS[i % len(RUN_COLORS)]
                  for i, name in enumerate(sorted(runs.run.unique()))}

        table = spread_table(runs, baseline)
        table_path = os.path.join(out_dir, f"pred_spread_{split}.tsv")
        table.to_csv(table_path, sep="\t", index=False,
                     float_format="%.4f")
        print(f"wrote {table_path}")

        for stem, subtitle, subset in figure_groups(runs, args.per):
            figure_path = os.path.join(
                out_dir, f"pred_distribution_{split}{stem}.png")
            draw(subset, baseline, split, args.bins, args.ncols, colors,
                 subtitle, figure_path)
            print(f"wrote {figure_path}")

        summary = (table[table.run != "baseline"]
                   .groupby("run")[["sd_ratio", "pred_range", "true_range"]]
                   .median())
        print(f"\n{SPLIT_TITLES.get(split, split)}  "
              f"(median over {runs[STRAIN_COL].nunique()} strains)")
        print(summary.to_string(float_format="%.3f"))


if __name__ == "__main__":
    main()