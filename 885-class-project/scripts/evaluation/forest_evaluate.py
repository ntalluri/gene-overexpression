"""
Predict and score the saved random forest models.

    python -m scripts.evaluation.forest_evaluate results/models_forest_smart_categorical.joblib
    python -m scripts.evaluation.forest_evaluate results/models_... --test

min_samples_leaf is chosen per strain by the lowest val MSE. --test reports
test at those same values, so test never influences the choice.

Writes, next to the bundle, for each split scored:
    predictions_<tag>_<split>.tsv.gz   one row per gene, strain and leaf size
    metrics_<tag>_<split>.tsv          mse, rmse, r2 per strain and leaf size,
                                       with the val-selected one flagged

No model is refit. Baselines live in their own script and can be compared
against the saved predictions.
"""

import argparse
import os

import numpy as np
import pandas as pd
import joblib

from scripts.models.forest import load_splits, GENE_COL, STRAIN_COL, Y_COL

# The forest's regularizer, in the place ridge puts alpha.
PARAM_COL = "min_samples_leaf"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle", help="models_*.joblib from the fitting script")
    p.add_argument("--test", action="store_true",
                   help="also report test at the leaf sizes val chose")
    return p.parse_args()


def predict(bundle, df, split_name):
    """
    One row per gene, strain and leaf size.
    """
    # Rebuild the features with the blocks fitted during training, so the
    # statistics and column order are the ones the trees expect. The full frame
    # is passed: the rnaseq block needs the strain column, and every block
    # returns one row per row of the frame.
    X = pd.concat([b.transform(df) for b in bundle["blocks"]], axis=1)
    assert list(X.columns) == bundle["columns"], \
        f"{split_name}: feature columns changed since the models were fit"
    assert len(X) == len(df), \
        f"{split_name}: {len(X)} feature rows for {len(df)} split rows"

    Xarr = X.to_numpy()
    y_all = df[Y_COL].to_numpy()
    gene_all = df[GENE_COL].to_numpy()

    out = []
    for strain, fits in bundle["models"].items():
        mask = (df[STRAIN_COL] == strain).to_numpy()
        for leaf, model in fits.items():
            out.append(pd.DataFrame({
                GENE_COL: gene_all[mask],
                STRAIN_COL: strain,
                PARAM_COL: leaf,
                "y_true": y_all[mask],
                "y_pred": model.predict(Xarr[mask]),
            }))
    return pd.concat(out, ignore_index=True)


def score(d):
    mse = ((d.y_true - d.y_pred) ** 2).mean()
    return pd.Series({
        "n": len(d),
        "mse": mse,
        "rmse": np.sqrt(mse),
        "r2": 1 - mse / d.y_true.var(ddof=0),
    })


def score_all(preds):
    """
    mse, rmse and r2 for every strain and leaf size.
    """
    return (preds.groupby([STRAIN_COL, PARAM_COL])
            .apply(score, include_groups=False)
            .reset_index()
            .astype({"n": int}))


def main():
    args = parse_args()
    bundle = joblib.load(args.bundle)
    splits = load_splits(bundle["args"]["split"])

    out_dir = os.path.dirname(args.bundle) or "."
    tag = os.path.basename(args.bundle).replace("models_", "").replace(".joblib", "")

    # The leaf size is chosen here, on val, and nowhere else.
    val_preds = predict(bundle, splits["val"], "val")
    val_metrics = score_all(val_preds)
    chosen = (val_metrics.loc[val_metrics.groupby(STRAIN_COL).mse.idxmin()]
              .set_index(STRAIN_COL)[PARAM_COL])

    to_report = [("val", val_preds, val_metrics)]
    if args.test:
        test_preds = predict(bundle, splits["test"], "test")
        to_report.append(("test", test_preds, score_all(test_preds)))

    for split_name, preds, metrics in to_report:
        metrics["selected"] = [chosen[s] == p for s, p
                               in zip(metrics[STRAIN_COL], metrics[PARAM_COL])]

        preds.to_csv(f"{out_dir}/predictions_{tag}_{split_name}.tsv.gz",
                     sep="\t", index=False)
        metrics.to_csv(f"{out_dir}/metrics_{tag}_{split_name}.tsv",
                       sep="\t", index=False)

        best = metrics[metrics.selected].drop(columns="selected")
        print(f"\n{tag}: {split_name} at the val-selected {PARAM_COL}\n")
        print(best.sort_values("r2")
                  .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        print(f"\nmean r2 {best.r2.mean():.4f}")


if __name__ == "__main__":
    main()