"""
Per-strain ridge regression: gene features -> fitness_score.

One model per strain, fit on the train genes that strain actually measured.

Every alpha in ALPHAS is fit, scored on val, and thrown away except the best
one per strain, so only the winners are saved.

example command to run:

python -m scripts.models.ridge --split random (or smart) --data categorical continuous rnaseq (must include at least one feature type)
"""

import argparse
import os
import time

from functools import partial

import numpy as np
import pandas as pd
import joblib

from sklearn.linear_model import Ridge

from scripts.features.categorical_features import CategoricalFeatures
from scripts.features.continuous_features import ContinuousFeatures
from scripts.features.rna_seq_features import RnaSeqFeatures

SPLIT_DIR = "data/split/prepped"
OUT_DIR = "results"

GENE_COL = "UID"
STRAIN_COL = "strain"
Y_COL = "fitness_score"


# Ridge penalty grid. One alpha is chosen per strain by val r2.
#
# The floor is 10, not 0.001: the feature matrices are collinear enough that
# the normal equations are near-singular below that, and those alphas never
# win anyway. Log spacing because alpha acts multiplicatively, so the ratio
# between neighbours is what matters, not the difference.
ALPHAS =  np.logspace(0, 6, 101)

# Add the next data type here. The key is what --data accepts, the string is
# its --help line.
BLOCKS = {
    "categorical": (partial(CategoricalFeatures, add_indicator=True, fill_value=0.0),
                    "0/1 annotation indicators (GO terms, RBP targets, regulator "
                    "targets). NaN filled with 0, plus one missing__ indicator "
                    "per column"),

    "continuous": (partial(ContinuousFeatures, add_indicator=True, fill="median",
                           standardize=True),
                   "per-gene measurements and sequence properties (abundance, "
                   "half-life, length, composition, disorder). NaN filled with the "
                   "train median, then standardized on train, plus one missing__ "
                   "indicator per column"),

    "rnaseq": (partial(RnaSeqFeatures, add_indicator=True, fill="median",
                       standardize=False),
               "edgeR log2 expression ratio per gene per strain, against the "
               "cross-strain mean. The only block whose value depends on the "
               "strain. Genes edgeR dropped for low counts are filled with the "
               "train median and flagged by missing__rnaseq"),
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
    assert len(feature_names) == len(set(feature_names)), "feature tables share a column name"

    features = {split_name: pd.concat([block.transform(frame) for block in blocks],
                                      axis=1)
                for split_name, frame in splits.items()}
    for split_name, frame in features.items():
        assert len(frame) == len(splits[split_name]), (f"{split_name}: {len(frame)} feature rows for " f"{len(splits[split_name])} split rows")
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
    # Each alpha is fit, scored on val, and dropped unless it is the best so
    # far. Only one model per strain is ever held.

    strains = sorted(splits["train"][STRAIN_COL].unique())
    print(f"{len(ALPHAS)} alphas x {len(strains)} strains "
          f"= {len(ALPHAS) * len(strains)} models\n", flush=True)

    best_models, chosen_alpha, all_scores, val_predictions = {}, {}, [], []
    for strain_number, strain in enumerate(strains, 1):
        started = time.time()
        train_mask = (splits["train"][STRAIN_COL] == strain).to_numpy()
        val_mask = (splits["val"][STRAIN_COL] == strain).to_numpy()

        train_features = feature_arrays["train"][train_mask]
        train_fitness = splits["train"][Y_COL].to_numpy()[train_mask]
        val_features = feature_arrays["val"][val_mask]
        val_fitness = splits["val"][Y_COL].to_numpy()[val_mask]

        best_so_far = None
        for alpha in ALPHAS:
            model = Ridge(alpha=alpha).fit(train_features, train_fitness)
            predictions = pd.DataFrame({"y_true": val_fitness,
                                        "y_pred": model.predict(val_features)})
            scores = score(predictions)
            all_scores.append({STRAIN_COL: strain, "alpha": alpha,
                               **scores.to_dict()})
            if best_so_far is None or scores.r2 > best_so_far[0]:
                best_so_far = (scores.r2, alpha, model, predictions)

        best_r2, best_alpha, best_model, best_predictions = best_so_far
        best_models[strain] = best_model
        chosen_alpha[strain] = best_alpha
        val_predictions.append(best_predictions.assign(
            **{GENE_COL: splits["val"].loc[val_mask, GENE_COL].to_numpy(),
               STRAIN_COL: strain, "alpha": best_alpha}))

        print(f"{strain_number:2d}/{len(strains)} {strain:10s} "
              f"n_train={train_mask.sum():5d} best alpha {best_alpha:9.4g}  "
              f"val r2 {best_r2:+.4f}  {time.time() - started:.0f}s", flush=True)

    # ------- SAVE --------------------------------------------------------
    os.makedirs(args.out_dir, exist_ok=True)
    tag = f"ridge_{args.split}_{'-'.join(data)}"

    # The winners only. Blocks come along so test can be transformed the same
    # way without refitting anything.
    joblib.dump({"models": best_models, "blocks": blocks, "columns": columns,
                 "alphas": list(ALPHAS), "chosen": chosen_alpha,
                 "args": vars(args)},
                f"{args.out_dir}/models_{tag}.joblib", compress=3)

    # Every alpha's val score, with the winner flagged.
    metrics = pd.DataFrame(all_scores).astype({"n": int})
    metrics["selected"] = [chosen_alpha[strain] == alpha for strain, alpha
                           in zip(metrics[STRAIN_COL], metrics.alpha)]
    metrics.to_csv(f"{args.out_dir}/metrics_{tag}_val.tsv", sep="\t", index=False)

    pd.concat(val_predictions, ignore_index=True)[
        [GENE_COL, STRAIN_COL, "alpha", "y_true", "y_pred"]].to_csv(
        f"{args.out_dir}/predictions_{tag}_val.tsv.gz", sep="\t", index=False)

    megabytes = os.path.getsize(f"{args.out_dir}/models_{tag}.joblib") / 1e6
    print(f"\nwrote models_{tag}.joblib "
          f"({megabytes:.0f} MB, {len(best_models)} models)")
    print(f"wrote metrics_{tag}_val.tsv")
    print(f"wrote predictions_{tag}_val.tsv.gz")


if __name__ == "__main__":
    main()