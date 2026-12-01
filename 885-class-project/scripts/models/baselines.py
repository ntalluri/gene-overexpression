"""
Strain baseline: one-hot strain names, fit by ordinary least squares.

    python -m scripts.models.baselines --split random
    python -m scripts.models.baselines --split smart

The design matrix is the one-hot of strain identity, 14 columns for 15 strains
with the first level dropped. Gene identity is not encoded and no gene feature
is read, so the model knows only which strain a row came from. It therefore
predicts one value per strain, and least squares makes that value the strain's
train mean.

We are still splitting on the genes so we have a train val and test split based on different sets of genes per strain

That is the floor every other model has to clear. A per-strain model scoring
no better than this has learned nothing from its gene features.

Writes baseline_scores_<split>.tsv and baseline_predictions_<split>.tsv.gz.
"""

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from scripts.features.one_hot_encoded_features import OneHotDesign

SPLIT_DIR = "data/split/prepped"
OUT_DIR = "results"

GENE_COL = "UID"
STRAIN_COL = "strain"
Y_COL = "fitness_score"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=["random", "smart"], required=True,
                   help="random = random 70/15/15 by gene, smart = DataSAIL C1e")
    p.add_argument("--out-dir", default=OUT_DIR)
    return p.parse_args()


def load_splits(split):
    return {name: pd.read_csv(f"{SPLIT_DIR}/{name}_{split}.tsv", sep="\t")
            for name in ("train", "val", "test")}


def main():
    args = parse_args()
    splits = load_splits(args.split)
    train = splits["train"]

    # One column per train strain, minus the dropped reference level. Every
    # strain appears in every split, so nothing arrives as an unseen level and
    # the all-zero-row problem that the gene block has does not apply here.
    
    onehot = OneHotDesign().fit(train)

    X_train = onehot.transform(train, STRAIN_COL)
    y_train = train[Y_COL].to_numpy()

    model = LinearRegression().fit(X_train, y_train)

    preds = []
    for split_name, df in splits.items():
        preds.append(pd.DataFrame({
            GENE_COL: df[GENE_COL].to_numpy(),
            STRAIN_COL: df[STRAIN_COL].to_numpy(),
            "split": split_name,
            "y_true": df[Y_COL].to_numpy(),
            "y_pred": model.predict(onehot.transform(df, STRAIN_COL)),
        }))
    preds = pd.concat(preds, ignore_index=True)

    # ------- weights -----------------------------------------------------
    # The reference strain's prediction is w0. Every other strain is w0 + w.
    # Those should equal the train strain means, which is the check that the
    # regression learned what it is supposed to.
    levels = onehot.strain_levels
    train_strain_mean = train.groupby(STRAIN_COL)[Y_COL].mean().reindex(levels)
    w = np.r_[0.0, model.coef_]

    weights = pd.DataFrame({
        STRAIN_COL: levels,
        "w": w,
        "w0 + w": model.intercept_ + w,
        "train strain mean": train_strain_mean.to_numpy(),
    })
    recovery = np.abs(weights["w0 + w"] - weights["train strain mean"]).max()

    # ------- score -------------------------------------------------------
    # Same three metrics the evaluate scripts compute, defined the same way, so
    # these numbers sit in the same table as the model numbers.
    #
    # r2 is against each group's own variance, so a negative value means the
    # model does worse than predicting that group's mean. Per strain it is zero
    # by construction: within a strain the prediction is a constant.
    def score(d):
        mse = ((d.y_true - d.y_pred) ** 2).mean()
        return pd.Series({
            "n": len(d),
            "mse": mse,
            "rmse": np.sqrt(mse),
            "r2": 1 - mse / d.y_true.var(ddof=0),
        })

    by_strain = (preds.groupby(["split", STRAIN_COL])
                 .apply(score, include_groups=False)
                 .reset_index()
                 .astype({"n": int}))

    os.makedirs(args.out_dir, exist_ok=True)
    preds.to_csv(f"{args.out_dir}/baseline_predictions_{args.split}.tsv.gz",
                 sep="\t", index=False)
    by_strain.to_csv(f"{args.out_dir}/baseline_scores_{args.split}.tsv",
                     sep="\t", index=False)

    print(f"strain one-hot baseline, {args.split} split")
    print(f"w0 = {model.intercept_:.4f} "
          f"(train mean of the reference strain {levels[0]})")
    print(f"max |w0 + w - train strain mean| = {recovery:.1e}\n")
    print(weights.to_string(index=False, float_format=lambda v: f"{v:+.4f}"))
    for split_name in ("val", "test"):
        print(f"\nper strain, {split_name}")
        print(by_strain[by_strain.split == split_name].drop(columns="split")
              .to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()