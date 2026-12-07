"""
Per-strain random forest: gene features -> fitness_score.

One model per strain, fit on the train genes that strain actually measured.

Trees handle NaN natively and are invariant to feature scale, so the blocks are
configured here with fill=None, no standardization and no missing indicators.
The trees learn which side of a split missing values go to.

Every setting in PARAM_GRID is fit, scored on val, and thrown away except the
best one per strain. Only the winners are saved, so the bundle stays small: a
single forest grown with min_samples_leaf=1 is about 76 MB, so keeping the whole
grid would be gigabytes and slow to load.

example command to run:

python -m scripts.models.forest --split random (or smart) --data categorical continuous rnaseq (must include at least one feature type)
"""

import argparse
import itertools
import os
import time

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

PARAM_GRID = {
    "n_estimators": [100, 300],
    "criterion": ["squared_error"],
    "max_depth": [None],
    "max_leaf_nodes": [None],
    "min_samples_leaf": [1, 5, 10, 20, 30, 50],
    "min_samples_split": [2, 5, 10],
    "max_features": ["sqrt", "log2", 20, 40, 60],
    "bootstrap": [True, False],
}

# Add the next data type here. The key is what --data accepts, the string is
# its --help line. fill=None everywhere: the trees handle the NaN themselves.
BLOCKS = {
    "categorical": (partial(CategoricalFeatures, add_indicator=False, fill_value=None),
                    "0/1 annotation indicators (GO terms, RBP targets, regulator "
                    "targets), NaN left in place so the tree decides which side "
                    "an unscored gene belongs on"),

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
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=["random", "smart"], default="random",
                        help="which gene split to read from %s" % SPLIT_DIR)
    parser.add_argument("--data", nargs="+", choices=sorted(BLOCKS), required=True,
                        help="one or more feature tables, concatenated. "
                             + "; ".join(f"{key}: {helptext}"
                                         for key, (_, helptext) in BLOCKS.items()))
    parser.add_argument("--out-dir", default=OUT_DIR)
    parser.add_argument("--n-jobs", type=int, default=-1,
                        help="cores for tree fitting, -1 uses all of them")
    return parser.parse_args()


def score(predictions):
    """
    mse, rmse and r2 for a frame holding y_true and y_pred.

    r2 is against the group's own variance, so a negative value means the model
    does worse than predicting that group's mean.
    """
    mean_squared = ((predictions.y_true - predictions.y_pred) ** 2).mean()
    return pd.Series({
        "n": len(predictions),
        "mse": mean_squared,
        "rmse": np.sqrt(mean_squared),
        "r2": 1 - mean_squared / predictions.y_true.var(ddof=0),
    })


def build_params():
    """
    Every combination in PARAM_GRID, in a fixed order.

    oob_score rides along with bootstrap rather than being listed: out-of-bag
    estimation needs the bootstrap, and sklearn raises if asked for it without.
    """
    param_names = list(PARAM_GRID)
    settings = []
    for values in itertools.product(*(PARAM_GRID[name] for name in param_names)):
        params = dict(zip(param_names, values))
        params["oob_score"] = bool(params["bootstrap"])
        settings.append(params)
    return settings


def load_splits(split):
    """
    train/val/test long frames splits, one row per gene-strain pair.

    Split is per gene: a gene is in exactly one of train/val/test across all
    strains, so no gene leaks between splits.
    """
    splits = {}
    for split_name in ("train", "val", "test"):
        path = os.path.join(SPLIT_DIR, f"{split_name}_{split}.tsv")
        splits[split_name] = pd.read_csv(path, sep="\t")
    return splits


def build_features(splits, data):
    """
    Feature matrices for every split, fit on train genes only.
    """
    blocks = [BLOCKS[block_name][0]().fit(splits["train"]) for block_name in data]

    feature_names = [name for block in blocks for name in block.feature_names()]
    assert len(feature_names) == len(set(feature_names)), \
        "feature tables share a column name"

    features = {split_name: pd.concat([block.transform(frame) for block in blocks],
                                      axis=1)
                for split_name, frame in splits.items()}
    for split_name, frame in features.items():
        assert len(frame) == len(splits[split_name]), \
            (f"{split_name}: {len(frame)} feature rows for "
             f"{len(splits[split_name])} split rows")
    return blocks, features


def main():
    args = parse_args()
    data = list(dict.fromkeys(args.data))  # dedupe repeated --data values
    splits = load_splits(args.split)

    # ------- DATA --------------------------------------------------------
    blocks, features = build_features(splits, data)
    feature_arrays = {split_name: frame.to_numpy()
                      for split_name, frame in features.items()}
    columns = list(features["train"].columns)
    print(f"features ready for {data}: {len(columns)} columns, "
          f"{len(features['train'])} train rows", flush=True)

    # ------- FIT AND SELECT ----------------------------------------------
    # Each setting is fit, scored on val, and dropped unless it is the best so
    # far. Only one forest per strain is ever held, so memory stays flat.

    settings = build_params()
    strains = sorted(splits["train"][STRAIN_COL].unique())
    print(f"{len(settings)} settings x {len(strains)} strains "
          f"= {len(settings) * len(strains)} forests\n", flush=True)

    best_models, chosen_param_id, all_scores, val_predictions = {}, {}, [], []
    for strain_number, strain in enumerate(strains, 1):
        print(f"Training strain {strain}")
        started = time.time()
        train_mask = (splits["train"][STRAIN_COL] == strain).to_numpy()
        val_mask = (splits["val"][STRAIN_COL] == strain).to_numpy()

        train_features = feature_arrays["train"][train_mask]
        train_scores = splits["train"][Y_COL].to_numpy()[train_mask]
        val_features = feature_arrays["val"][val_mask]
        val_scores = splits["val"][Y_COL].to_numpy()[val_mask]

        best_so_far = None
        for param_id, params in enumerate(settings):
            forest = RandomForestRegressor(n_jobs=args.n_jobs, random_state=0,
                                           **params).fit(train_features, train_scores)
            predictions = pd.DataFrame({"y_true": val_scores,
                                        "y_pred": forest.predict(val_features)})
            scores = score(predictions)
            all_scores.append({STRAIN_COL: strain, "param_id": param_id,
                               **scores.to_dict()})
            if best_so_far is None or scores.r2 > best_so_far[0]:
                best_so_far = (scores.r2, param_id, forest, predictions)

        best_r2, best_param_id, best_forest, best_predictions = best_so_far
        best_models[strain] = best_forest
        chosen_param_id[strain] = best_param_id
        val_predictions.append(best_predictions.assign(
            **{GENE_COL: splits["val"].loc[val_mask, GENE_COL].to_numpy(),
               STRAIN_COL: strain, "param_id": best_param_id}))

        print(f"{strain_number:2d}/{len(strains)} {strain:10s} "
              f"n_train={train_mask.sum():5d} best param_id {best_param_id:3d}  "
              f"val r2 {best_r2:+.4f}  trained in {time.time() - started:.0f}s", flush=True)

    # ------- SAVE --------------------------------------------------------
    os.makedirs(args.out_dir, exist_ok=True)
    tag = f"forest_{args.split}_{'-'.join(data)}"

    # The winners only. Blocks come along so test can be transformed the same
    # way without refitting anything.
    joblib.dump({"models": best_models, "blocks": blocks, "columns": columns,
                 "params": settings, "chosen": chosen_param_id,
                 "args": vars(args)},
                f"{args.out_dir}/models_{tag}.joblib", compress=3)

    # Every setting's val score, with the winner flagged and its params joined.
    metrics = pd.DataFrame(all_scores).astype({"n": int})
    metrics["selected"] = [chosen_param_id[strain] == param_id
                           for strain, param_id
                           in zip(metrics[STRAIN_COL], metrics.param_id)]
    settings_table = pd.DataFrame(settings).rename_axis("param_id").reset_index()
    metrics.merge(settings_table, on="param_id").to_csv(
        f"{args.out_dir}/metrics_{tag}_val.tsv", sep="\t", index=False)

    pd.concat(val_predictions, ignore_index=True)[
        [GENE_COL, STRAIN_COL, "param_id", "y_true", "y_pred"]].to_csv(
        f"{args.out_dir}/predictions_{tag}_val.tsv.gz", sep="\t", index=False)

    megabytes = os.path.getsize(f"{args.out_dir}/models_{tag}.joblib") / 1e6
    print(f"\nwrote models_{tag}.joblib "
          f"({megabytes:.0f} MB, {len(best_models)} forests)")
    print(f"wrote metrics_{tag}_val.tsv")
    print(f"wrote predictions_{tag}_val.tsv.gz")


if __name__ == "__main__":
    main()