"""
PCA of each feature block, with genes colored by their OE fitness score.

One figure per feature block. Each figure holds one panel per strain, and the
points are colored by that strain's measured fitness score. Missing values are
filled by each block's own default, which is 0 for the categorical block and
the train median for the continuous and RNA-seq blocks, so the coordinates are
the same ones the models were fit on.

Two of the blocks are gene level: a gene has one categorical vector and one
continuous vector no matter which strain is being predicted. Those get a single
PCA over genes, and the 15 panels share coordinates and differ only in color.
The RNA-seq block is strain level, so it gets a separate PCA inside each strain
and the panels do not share coordinates.

PCA keeps the directions of largest feature variance, which are not necessarily
the directions related to fitness score. A figure showing no color structure is
therefore not proof that the features carry nothing. The association table
written alongside the figures is the quantitative companion: it reports how
much of the fitness score the leading components explain.

example command to run:

python -m scripts.investigation.pca_features --split random --data categorical continuous rnaseq
"""

import argparse
import os

from functools import partial

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression

from scripts.features.categorical_features import CategoricalFeatures
from scripts.features.continuous_features import ContinuousFeatures
from scripts.features.rna_seq_features import RnaSeqFeatures

SPLIT_DIR = "data/split/prepped"
OUT_DIR = "results/pca"

GENE_COL = "UID"
STRAIN_COL = "strain"
Y_COL = "fitness_score"

# Same block settings the models use, so the PCA runs on the matrix the models
# were given rather than on a separately imputed one.
BLOCKS = {
    "categorical": partial(CategoricalFeatures, add_indicator=True,
                           fill_value=0.0),
    "continuous": partial(ContinuousFeatures, add_indicator=True, fill="median",
                          standardize=True),
    "rnaseq": partial(RnaSeqFeatures, add_indicator=True, fill="median",
                      standardize=False),
}

# The RNA-seq block is the only one whose value depends on the strain, so it is
# the only one that needs its own PCA per strain.
PER_STRAIN_BLOCKS = {"rnaseq"}

BLOCK_LABELS = {"rnaseq": "RNA-seq"}

SPLIT_TITLES = {"random": "Random split",
                "smart": "Protein sequence similarity split"}

# Diverging and centered on zero, which is the score of a gene whose
# overexpression changed nothing.
CMAP = "RdBu_r"


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=["random", "smart"], default="random",
                        help="which split the blocks are fit on; only the train "
                             "genes contribute fill and scaling statistics")
    parser.add_argument("--data", nargs="+", default=sorted(BLOCKS),
                        choices=sorted(BLOCKS))
    parser.add_argument("--out-dir", default=OUT_DIR)
    parser.add_argument("--components", type=int, default=10,
                        help="components to fit; the figure always draws the "
                             "first two and the table uses all of them")
    parser.add_argument("--keep-indicators", action="store_true",
                        help="keep the missing__ columns in the PCA input. They "
                             "record data availability rather than biology, so "
                             "by default they are dropped and genes do not "
                             "cluster by their missingness pattern")
    parser.add_argument("--ncols", type=int, default=5,
                        help="panel columns in each figure")
    parser.add_argument("--point-size", type=float, default=4.0)
    return parser.parse_args()


def block_label(name):
    return BLOCK_LABELS.get(name, name)


def load_splits(split):
    """
    train/val/test long frames, one row per gene-strain pair.
    """
    return {name: pd.read_csv(os.path.join(SPLIT_DIR, f"{name}_{split}.tsv"),
                              sep="\t")
            for name in ("train", "val", "test")}


def drop_indicators(frame):
    keep = [column for column in frame.columns
            if not str(column).startswith("missing__")]
    return frame[keep]


def fit_pca(frame, components):
    """
    PCA coordinates and explained variance for one feature matrix.

    The matrix is centered by PCA itself. The continuous block arrives already
    standardized on train and the categorical block is 0/1, so no further
    scaling is applied here; scaling the categorical columns would upweight
    rare annotations, which is a different analysis.
    """
    matrix = frame.to_numpy(dtype=np.float32)
    assert np.isfinite(matrix).all(), "PCA input still holds NaN or inf"
    n_components = min(components, matrix.shape[0], matrix.shape[1])
    model = PCA(n_components=n_components, svd_solver="randomized",
                random_state=0)
    return model.fit_transform(matrix), model.explained_variance_ratio_


def association(coordinates, y):
    """
    How much of the fitness score the components carry, for one strain.

    The Spearman values cover the two components the figure draws. The r2 is an
    ordinary least squares fit of the score on every component kept, which is
    an upper bound on what a linear model could read off this projection.
    """
    row = {}
    for index in range(min(2, coordinates.shape[1])):
        rho, pvalue = spearmanr(coordinates[:, index], y)
        row[f"spearman_pc{index + 1}"] = rho
        row[f"p_pc{index + 1}"] = pvalue
    fitted = LinearRegression().fit(coordinates, y)
    residual = y - fitted.predict(coordinates)
    row["r2_all_pcs"] = 1 - (residual ** 2).mean() / y.var(ddof=0)
    row["n_pcs"] = coordinates.shape[1]
    return row


def draw(panels_data, variance, name, split, args, out_path):
    """
    One panel per strain. panels_data maps strain to (coordinates, y, variance).
    """
    strains = sorted(panels_data)
    scores = np.concatenate([panels_data[strain][1] for strain in strains])
    limit = np.percentile(np.abs(scores), 98)

    # A block holding a single feature has nothing to project: PCA of one
    # column returns that column back, rescaled. Those blocks are drawn as the
    # feature value against the fitness score, which is the plot that carries
    # the information PCA would have been asked for.
    flat = panels_data[strains[0]][0].shape[1] < 2

    nrows = int(np.ceil(len(strains) / args.ncols))
    figure, axes = plt.subplots(nrows, args.ncols,
                                figsize=(3.3 * args.ncols, 3.0 * nrows),
                                layout="constrained")
    axes = np.atleast_1d(axes).ravel()

    for panel, strain in zip(axes, strains):
        coordinates, y, strain_variance = panels_data[strain]
        # Most genes sit near zero, so the strongly affected ones are drawn
        # last and stay visible instead of being buried under the bulk.
        order = np.argsort(-y)
        horizontal = coordinates[order, 0]
        vertical = y[order] if flat else coordinates[order, 1]
        dots = panel.scatter(horizontal, vertical,
                             c=y[order], cmap=CMAP, vmin=-limit, vmax=limit,
                             s=args.point_size, linewidths=0, alpha=0.85)
        panel.set_title(strain, fontsize=10)
        if flat:
            panel.set_xlabel(f"{block_label(name)} value", fontsize=8)
            panel.set_ylabel("fitness effect score", fontsize=8)
        else:
            panel.set_xlabel(f"PC1 ({strain_variance[0] * 100:.1f}%)", fontsize=8)
            panel.set_ylabel(f"PC2 ({strain_variance[1] * 100:.1f}%)", fontsize=8)
        panel.tick_params(labelsize=8)
        for side in ("top", "right"):
            panel.spines[side].set_visible(False)

    for panel in axes[len(strains):]:
        panel.set_visible(False)

    if flat:
        headline = (f"{block_label(name)} features: the single feature value "
                    f"against the fitness effect score, one panel per strain")
    else:
        shared = "" if name in PER_STRAIN_BLOCKS else ", shared coordinates"
        headline = (f"{block_label(name)} features: PCA of the genes colored "
                    f"by fitness effect score{shared}")
    figure.suptitle(f"{SPLIT_TITLES.get(split, split)}, {headline}", fontsize=12)
    bar = figure.colorbar(dots, ax=axes.tolist(), fraction=0.02, pad=0.01)
    bar.set_label("fitness effect score", fontsize=9)
    bar.ax.tick_params(labelsize=8)
    figure.savefig(out_path, dpi=200)
    plt.close(figure)


def main():
    args = parse_args()
    data = list(dict.fromkeys(args.data))
    splits = load_splits(args.split)
    os.makedirs(args.out_dir, exist_ok=True)

    long_frame = pd.concat(splits.values(), ignore_index=True)
    strains = sorted(long_frame[STRAIN_COL].unique())

    # One row per gene, for the blocks whose values do not depend on strain.
    genes = long_frame.drop_duplicates(subset=[GENE_COL]).reset_index(drop=True)

    rows = []
    for name in data:
        block = BLOCKS[name]().fit(splits["train"])
        panels = {}

        if name in PER_STRAIN_BLOCKS:
            for strain in strains:
                inside = long_frame[long_frame[STRAIN_COL] == strain]
                frame = block.transform(inside)
                if not args.keep_indicators:
                    frame = drop_indicators(frame)
                coordinates, variance = fit_pca(frame, args.components)
                y = inside[Y_COL].to_numpy()
                panels[strain] = (coordinates, y, variance)
                rows.append({"block": name, STRAIN_COL: strain, "n": len(y),
                             "n_features": frame.shape[1],
                             **association(coordinates, y)})
        else:
            frame = block.transform(genes)
            if not args.keep_indicators:
                frame = drop_indicators(frame)
            coordinates, variance = fit_pca(frame, args.components)
            index = pd.Series(np.arange(len(genes)), index=genes[GENE_COL])
            for strain in strains:
                inside = long_frame[long_frame[STRAIN_COL] == strain]
                position = index.reindex(inside[GENE_COL]).to_numpy()
                y = inside[Y_COL].to_numpy()
                panels[strain] = (coordinates[position], y, variance)
                rows.append({"block": name, STRAIN_COL: strain, "n": len(y),
                             "n_features": frame.shape[1],
                             **association(coordinates[position], y)})

        stem = "value" if next(iter(panels.values()))[0].shape[1] < 2 else "pca"
        figure_path = os.path.join(args.out_dir,
                                   f"{stem}_{name}_{args.split}.png")
        draw(panels, variance, name, args.split, args, figure_path)
        print(f"wrote {figure_path}")

    table = pd.DataFrame(rows)
    table_path = os.path.join(args.out_dir,
                              f"pca_association_{args.split}.tsv")
    table.to_csv(table_path, sep="\t", index=False, float_format="%.4f")
    print(f"wrote {table_path}\n")

    summary = table.groupby("block")[["spearman_pc1", "spearman_pc2",
                                      "r2_all_pcs"]].median()
    print(f"{SPLIT_TITLES.get(args.split, args.split)}  "
          f"(median over {len(strains)} strains)")
    print(summary.to_string(float_format="%.3f"))


if __name__ == "__main__":
    main()