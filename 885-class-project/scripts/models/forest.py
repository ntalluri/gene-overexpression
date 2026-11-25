"""
Per-strain random forest: gene features -> fitness_score.

One model per strain, fit on the train genes that strain actually measured.

trees handle NaN natively and are invariant to feature scale, so
the blocks are configured here with fill=None, no standardization and no
missing indicators. The trees learn which side of a split missing values go to,
which is a cleaner test than imputing a median and flagging it.

The grid is over min_samples_leaf rather than a penalty. Models are saved in
the same bundle shape as ridge.py, so scripts/evaluation/ridge_evaluate.py
reads them unchanged. Its "alpha" column holds the leaf size here.

example command to run:

python -m scripts.models.forest --split random (or smart) --data categorical continuous rnaseq (must include at least one feature type)
"""

import argparse
import os

from functools import partial

import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestRegressor

from scripts.features.categorical_features import CategoricalFeatures
from scripts.features.continuous_features import ContinuousFeatures
from scripts.features.rna_seq_features import RnaSeqFeatures

SPLIT_DIR = "data/split/prepped"
OUT_DIR = "results"

GENE_COL = "UID"
STRAIN_COL = "strain"
Y_COL = "fitness_score"

# Forest settings shared by every model.
#   n_estimators   more trees only reduce variance, they do not overfit
#   max_features   "sqrt" picks ~63 of 4000 columns per split, which keeps the
#                  trees decorrelated and the fit fast
#   oob_score      a free validation estimate from the rows each tree did not
#                  see, independent of the val split
N_ESTIMATORS = 300
MAX_FEATURES = "sqrt"

# The forest's regularizer. One value is chosen per strain by val MSE in
# evaluation.ridge_evaluate, the same way an alpha is.
#   1   leaves hold a single gene, so train is memorized
#   20  leaves hold at least 20 genes, so predictions are group averages
LEAF_SIZES = [1, 5, 20]

# Add the next data type here. The key is what --data accepts, the string is
# its --help line. fill=None everywhere: the trees handle the NaN themselves.
BLOCKS = {
    "categorical": (partial(CategoricalFeatures, add_indicator=False, fill_value=0.0),
                    "0/1 annotation indicators (GO terms, RBP targets, regulator "
                    "targets). 0 means not annotated, which is a real value for a "
                    "tree to split on"),

    "continuous": (partial(ContinuousFeatures, add_indicator=False, fill=None,
                           standardize=False),
                   "per-gene measurements and sequence properties (abundance, "
                   "half-life, length, composition, disorder), raw units with NaN "
                   "left in place"),

    "rnaseq": (partial(RnaSeqFeatures, add_indicator=False, fill=None,
                       standardize=False),
               "edgeR log2 expression ratio per gene per strain, against the "
               "cross-strain mean. The only block whose value depends on the "
               "strain. Genes edgeR dropped for low counts stay NaN"),
}


def parse_args():
    """
    parsing the arguments from the command line
    """
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    p.add_argument("--split", choices=["random", "smart"], default="random",
                   help="which gene split to read from %s" % SPLIT_DIR)

    p.add_argument("--data", nargs="+", choices=sorted(BLOCKS), required=True,
                   help="one or more feature tables, concatenated. "
                        + "; ".join(f"{k}: {d}" for k, (_, d) in BLOCKS.items()))

    p.add_argument("--out-dir", default=OUT_DIR)
    p.add_argument("--n-jobs", type=int, default=-1,
                   help="cores for tree fitting, -1 uses all of them")

    return p.parse_args()


def load_splits(split):
    """
    train/val/test long frames splits, one row per gene-strain pair.

    Split is per gene: a gene is in exactly one of
    train/val/test across all strains, so no gene leaks between splits.
    """
    out = {}
    for name in ("train", "val", "test"):
        path = os.path.join(SPLIT_DIR, f"{name}_{split}.tsv")
        out[name] = pd.read_csv(path, sep="\t")
    return out


def main():
    args = parse_args()
    data = list(dict.fromkeys(args.data))  # dedupe repeated --data values
    splits = load_splits(args.split)

    # ------- DATA --------------------------------------------------------
    # Fit on train genes only, then transform every split with those numbers.
    blocks = [BLOCKS[name][0]().fit(splits["train"]) for name in data]

    names = [c for b in blocks for c in b.feature_names()]
    assert len(names) == len(set(names)), "feature tables share a column name"

    X = {name: pd.concat([b.transform(df) for b in blocks], axis=1)
         for name, df in splits.items()}

    for name in X:
        assert len(X[name]) == len(splits[name]), \
            f"{name}: {len(X[name])} feature rows for {len(splits[name])} split rows"

    Xarr = {name: x.to_numpy() for name, x in X.items()}

    # ------- MODELS ------------------------------------------------------
    # One forest per strain per leaf size. Nothing is selected and nothing is
    # predicted here. Prediction and selection happen in a later script,
    # reading the bundle this one writes.

    models = {}
    for strain in sorted(splits["train"][STRAIN_COL].unique()):
        mask = (splits["train"][STRAIN_COL] == strain).to_numpy()
        X_train = Xarr["train"][mask]
        y_train = splits["train"][Y_COL].to_numpy()[mask]

        fits = {}
        for leaf in LEAF_SIZES:
            fits[leaf] = RandomForestRegressor(
                n_estimators=N_ESTIMATORS,
                max_features=MAX_FEATURES,
                min_samples_leaf=leaf,
                oob_score=True,
                n_jobs=args.n_jobs,
                random_state=0,
            ).fit(X_train, y_train)
        models[strain] = fits

        oob = "  ".join(f"leaf={k} oob_r2={v.oob_score_:+.4f}"
                        for k, v in fits.items())
        print(f"{strain:10s} n_train={mask.sum():5d} "
              f"n_features={X_train.shape[1]:5d}  {oob}")

    # ------- SAVE --------------------------------------------------------
    os.makedirs(args.out_dir, exist_ok=True)
    tag = f"forest_{args.split}_{'-'.join(data)}"

    joblib.dump(
        {
            "models": models,                     # {strain: {leaf: RandomForest}}
            "blocks": blocks,                     # fitted, hold the train statistics
            "columns": list(X["train"].columns),  # column order the trees assume
            "alphas": list(LEAF_SIZES),           # named for ridge_evaluate
            "args": vars(args),                   # which split and data this was
        },
        f"{args.out_dir}/models_{tag}.joblib",
        compress=3,
    )
    print(f"wrote {args.out_dir}/models_{tag}.joblib")


if __name__ == "__main__":
    main()