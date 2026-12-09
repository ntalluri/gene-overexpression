"""
Do genes that are closest in feature space have similar fitness effect scores?

For each gene, the k nearest genes in feature space are found, and the mean
absolute difference in measured score across those pairs is compared with what
the same genes give when the scores are shuffled. The statistic is local, which
is what the hypothesis is about: a Mantel test over every pair spends most of
its weight on distant pairs, where similarity in feature space was never
supposed to predict anything.

Three numbers come out per feature block and strain:

  nn_abs_diff    mean |y_i - y_j| over the k nearest neighbors of every gene
  null_abs_diff  the same quantity when the scores are shuffled, which is what
                 randomly paired genes in that strain give
  ratio          the two divided. Below 1 means neighbors agree more than
                 chance, and the distance from 1 is the effect size in a unit
                 that reads directly: a ratio of 0.90 means neighbor pairs
                 differ 10% less than random pairs

The same comparison is repeated over the closest --top-percent of all pairs,
which is the version that does not fix a neighbor count per gene.

Missing values are filled by each block's own default. The missing__ indicator
columns are dropped, so genes are not neighbors merely because the same
measurements are absent for both.

The metric matters more than it looks. Euclidean on the 0/1 categorical block
is the square root of Hamming distance, which is driven by how many
annotations a gene has rather than which ones it shares. Jaccard ignores
count. The two give different answers, so the metric used is recorded in the
output table.

example command to run:

python -m scripts.investigation.knn --data categorical continuous rnaseq
"""

import argparse
import os
import time

from functools import partial

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import pairwise_distances

from scripts.features.categorical_features import CategoricalFeatures
from scripts.features.continuous_features import ContinuousFeatures
from scripts.features.rna_seq_features import RnaSeqFeatures

SPLIT_DIR = "data/split/prepped"
OUT_DIR = "results/knn"

GENE_COL = "UID"
STRAIN_COL = "strain"
Y_COL = "fitness_score"

BLOCKS = {
    "categorical": partial(CategoricalFeatures, add_indicator=True,
                           fill_value=0.0),
    "continuous": partial(ContinuousFeatures, add_indicator=True, fill="median",
                          standardize=True),
    "rnaseq": partial(RnaSeqFeatures, add_indicator=True, fill="median",
                      standardize=False),
}

PER_STRAIN_BLOCKS = {"rnaseq"}

# Jaccard for the 0/1 block so that shared annotations count rather than
# annotation totals. Euclidean elsewhere, where the columns are measurements.
DEFAULT_METRIC = {"categorical": "jaccard",
                  "continuous": "euclidean",
                  "rnaseq": "euclidean"}

BLOCK_LABELS = {"rnaseq": "RNA-seq"}
BLOCK_COLORS = {"categorical": "#257de0", "continuous": "#f47230",
                "rnaseq": "#00b894"}


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=["random", "smart"], default="random",
                        help="only decides which genes supply the fill and "
                             "scaling statistics")
    parser.add_argument("--data", nargs="+", default=sorted(BLOCKS),
                        choices=sorted(BLOCKS))
    parser.add_argument("--out-dir", default=OUT_DIR)
    parser.add_argument("--metric", default=None,
                        help="override the per-block default metric "
                             f"({DEFAULT_METRIC})")
    parser.add_argument("-k", "--neighbors", type=int, default=10)
    parser.add_argument("--top-percent", type=float, default=1.0,
                        help="also report the closest this percent of all pairs")
    parser.add_argument("--permutations", type=int, default=999)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-figure", action="store_true")
    return parser.parse_args()


def block_label(name):
    return BLOCK_LABELS.get(name, name)


def load_splits(split):
    return {name: pd.read_csv(os.path.join(SPLIT_DIR, f"{name}_{split}.tsv"),
                              sep="\t")
            for name in ("train", "val", "test")}


def drop_indicators(frame):
    keep = [column for column in frame.columns
            if not str(column).startswith("missing__")]
    return frame[keep]


def distance_matrix(features, metric):
    """
    Full pairwise distance matrix.

    Jaccard goes through counts rather than scipy's pairwise loop: on a few
    thousand genes and a few thousand annotation columns the loop is hours and
    one matrix product is seconds. The identity used is
    jaccard = 1 - |A and B| / (|A| + |B| - |A and B|).
    """
    if metric == "jaccard":
        binary = (features > 0).astype(np.float32)
        intersection = binary @ binary.T
        totals = binary.sum(axis=1)
        union = totals[:, None] + totals[None, :] - intersection
        with np.errstate(invalid="ignore", divide="ignore"):
            distance = 1.0 - intersection / union
        # Two genes with no annotations at all have an empty union. They share
        # nothing measurable, so they sit at the far end rather than on top of
        # each other.
        distance[union == 0] = 1.0
        np.fill_diagonal(distance, 0.0)
        return distance.astype(np.float32)
    return pairwise_distances(features, metric=metric).astype(np.float32)


def nearest_neighbors(distance, k):
    """
    Index of the k nearest other genes for every gene.
    """
    masked = distance.copy()
    np.fill_diagonal(masked, np.inf)
    return np.argpartition(masked, k, axis=1)[:, :k]


def permutation_test(statistic, y, pair_rows, pair_cols, permutations, rng):
    """
    Mean |y_i - y_j| over a fixed set of pairs, against shuffled scores.

    Only the scores move. The pairs were chosen from the features alone, so
    shuffling the labels breaks any link between the two without disturbing
    which genes are neighbors.
    """
    null = np.empty(permutations)
    for index in range(permutations):
        shuffled = y[rng.permutation(len(y))]
        null[index] = np.abs(shuffled[pair_rows] - shuffled[pair_cols]).mean()
    pvalue = (np.sum(null <= statistic) + 1) / (permutations + 1)
    return null, pvalue


def draw_bars(table, out_path):
    """
    One bar per feature block per strain, against the all-pairs reference.

    Height is the mean absolute difference in fitness effect score. The gray
    bar is what randomly paired genes in that strain give, so a block's bar
    sitting below gray means its nearest neighbors agree more than chance.
    """
    strains = sorted(table[STRAIN_COL].unique())
    blocks = sorted(table.block.unique())
    series = blocks + ["all gene pairs"]
    neighbors = int(table.k.iloc[0])

    spots = np.arange(len(strains))
    width = 0.8 / len(series)

    figure, panel = plt.subplots(figsize=(1.0 * len(strains) + 3.0, 4.6),
                                 layout="constrained")

    for number, name in enumerate(series):
        offset = (number - (len(series) - 1) / 2) * width
        if name == "all gene pairs":
            # Identical in every block, since it depends on the scores alone.
            heights = [table[table[STRAIN_COL] == strain].null_abs_diff.iloc[0]
                       for strain in strains]
            color = "#8a8a8a"
            label = "same gene pairs, scores shuffled"
        else:
            inside = table[table.block == name].set_index(STRAIN_COL)
            heights = [inside.nn_abs_diff.get(strain, np.nan)
                       for strain in strains]
            color = BLOCK_COLORS.get(name, "#8a8a8a")
            label = (f"{block_label(name)} features "
                     f"(mean of top {neighbors} nearest per gene)")
        panel.bar(spots + offset, heights, width, color=color, label=label)

    panel.set_xticks(spots)
    panel.set_xticklabels(strains, rotation=45, ha="right", fontsize=9)
    panel.set_ylabel("mean absolute difference\nin fitness effect score",
                     fontsize=10)
    figure.suptitle("Do genes with similar features have similar fitness "
                    "effect scores?", fontsize=13)
    pairs = int(table.n_genes.iloc[0]) * neighbors
    panel.set_title(
    f"Every gene is paired with each of its {neighbors} nearest genes in "
    f"that feature space, and the bar is the mean |difference in score| "
    f"over all of those pairs. Gray keeps the same pairs but shuffles the "
    f"oe fitness scores across all genes, which is what randomly paired genes give.",
    fontsize=9, color="#4a4a4a", wrap=True)
    figure.legend(*panel.get_legend_handles_labels(), frameon=False,
                  fontsize=9, ncol=len(series), loc="outside lower center")
    panel.tick_params(labelsize=9)
    for side in ("top", "right"):
        panel.spines[side].set_visible(False)

    figure.savefig(out_path, dpi=200)
    plt.close(figure)


def main():
    args = parse_args()
    data = list(dict.fromkeys(args.data))
    splits = load_splits(args.split)
    os.makedirs(args.out_dir, exist_ok=True)

    long_frame = pd.concat(splits.values(), ignore_index=True)
    strains = sorted(long_frame[STRAIN_COL].unique())
    genes = long_frame.drop_duplicates(subset=[GENE_COL]).reset_index(drop=True)
    position = pd.Series(np.arange(len(genes)), index=genes[GENE_COL])

    rows = []
    for name in data:
        metric = args.metric or DEFAULT_METRIC[name]
        block = BLOCKS[name]().fit(splits["train"])

        # Gene level blocks give the same distances in every strain, so the
        # matrix is built once and only the scores change.
        shared = None
        if name not in PER_STRAIN_BLOCKS:
            features = drop_indicators(block.transform(genes))
            features = features.to_numpy(dtype=np.float32)
            started = time.time()
            shared = distance_matrix(features, metric)
            print(f"{name}: {features.shape[1]} features, {metric} distances "
                  f"for {len(genes)} genes in {time.time() - started:.0f}s",
                  flush=True)

        for strain in strains:
            started = time.time()
            rng = np.random.default_rng(args.seed)
            inside = long_frame[long_frame[STRAIN_COL] == strain]
            y = inside[Y_COL].to_numpy(dtype=np.float64)

            if shared is None:
                features = drop_indicators(block.transform(inside))
                distance = distance_matrix(
                    features.to_numpy(dtype=np.float32), metric)
            else:
                index = position.reindex(inside[GENE_COL]).to_numpy()
                distance = shared[np.ix_(index, index)]

            # ---- k nearest neighbors ----
            neighbors = nearest_neighbors(distance, args.neighbors)
            pair_rows = np.repeat(np.arange(len(y)), args.neighbors)
            pair_cols = neighbors.ravel()
            observed = np.abs(y[pair_rows] - y[pair_cols]).mean()
            null, pvalue = permutation_test(observed, y, pair_rows, pair_cols,
                                            args.permutations, rng)

            # ---- closest pairs overall ----
            triu_rows, triu_cols = np.triu_indices(len(y), k=1)
            pair_distance = distance[triu_rows, triu_cols]
            keep = max(1, int(len(pair_distance) * args.top_percent / 100))
            closest = np.argpartition(pair_distance, keep)[:keep]
            top_rows, top_cols = triu_rows[closest], triu_cols[closest]
            top_observed = np.abs(y[top_rows] - y[top_cols]).mean()
            top_null, top_p = permutation_test(top_observed, y, top_rows,
                                               top_cols, args.permutations, rng)

            rows.append({
                "block": name, STRAIN_COL: strain, "metric": metric,
                "n_genes": len(y), "k": args.neighbors,
                "nn_abs_diff": observed, "null_abs_diff": null.mean(),
                "ratio": observed / null.mean(),
                "z": (observed - null.mean()) / null.std(ddof=1),
                "p_perm": pvalue,
                "top_percent": args.top_percent, "top_pairs": keep,
                "top_abs_diff": top_observed,
                "top_ratio": top_observed / top_null.mean(),
                "top_p": top_p, "permutations": args.permutations})

            print(f"{name:12s} {strain:10s} n={len(y):5d} "
                  f"nn {observed:.4f} vs {null.mean():.4f} "
                  f"ratio {observed / null.mean():.4f}  p {pvalue:.4f}  "
                  f"{time.time() - started:.0f}s", flush=True)

    table = pd.DataFrame(rows)
    table_path = os.path.join(args.out_dir, "neighbor_phenotype.tsv")
    table.to_csv(table_path, sep="\t", index=False, float_format="%.5f")
    print(f"\nwrote {table_path}")

    if not args.no_figure:
        figure_path = os.path.join(args.out_dir, "neighbor_phenotype.png")
        draw_bars(table, figure_path)
        print(f"wrote {figure_path}")

    summary = table.groupby("block")[["nn_abs_diff", "null_abs_diff",
                                      "ratio", "top_ratio", "z"]].median()
    print(f"\nmedian over {len(strains)} strains")
    print(summary.to_string(float_format="%.4f"))


if __name__ == "__main__":
    main()