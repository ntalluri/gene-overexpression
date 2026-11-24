# """
# python -m scripts.evaluation.eval
# """



# import argparse
# import os

# import numpy as np
# import pandas as pd

# from functools import partial
# import joblib

# SPLIT_DIR = "data/split/prepped"
# OUT_DIR = "results"

# GENE_COL = "UID"
# STRAIN_COL = "strain"
# Y_COL = "fitness_score"

# def load_splits(split):
#     """
#     train/val/test long frames splits, one row per gene-strain pair.

#     Split is per gene: a gene is in exactly one of
#     train/val/test across all strains, so no gene leaks between splits.
#     """
#     out = {}
#     for name in ("train", "val", "test"):
#         path = os.path.join(SPLIT_DIR, f"{name}_{split}.tsv")
#         out[name] = pd.read_csv(path, sep="\t")
#     return out


# path = "results/models_smart_categorical.joblib" # TODO make this argument to pass in from the command line

# b = joblib.load(path)
# splits = load_splits(b["args"]["split"])

# genes = pd.DataFrame({GENE_COL: splits["test"][GENE_COL].drop_duplicates()})
# Xt = pd.concat([blk.transform(genes) for blk in b["blocks"]], axis=1)
# assert list(Xt.columns) == b["columns"]

# model = b["models"]["BC187"][b["alphas"][10]]

# print(model)

"""
Evaluate the saved ridge models on the validation split.

    python -m scripts.evaluation.evaluate results/models_smart_categorical.joblib

For every strain and every alpha, predicts val and scores it against a
feature-free baseline: that strain's mean over its train genes. The alpha with
the lowest val MSE is flagged as selected. No model is refit.

Writes metrics_<tag>.tsv next to the bundle.
"""

import argparse
import os

import numpy as np
import pandas as pd
import joblib

from scripts.models.ridge import load_splits, GENE_COL, STRAIN_COL, Y_COL


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle", help="models_*.joblib from the fitting script")
    return p.parse_args()


def main():
    args = parse_args()
    bundle = joblib.load(args.bundle)
    splits = load_splits(bundle["args"]["split"])

    # Rebuild the val features with the blocks fitted during training, so the
    # medians, scales and indicator columns are the ones the weights expect.
    genes = pd.DataFrame({GENE_COL: splits["val"][GENE_COL].drop_duplicates()})
    X_val_all = pd.concat([b.transform(genes) for b in bundle["blocks"]], axis=1)
    assert list(X_val_all.columns) == bundle["columns"], \
        "feature columns changed since the models were fit"

    rows = []
    for strain, fits in bundle["models"].items():
        train_rows = splits["train"][splits["train"][STRAIN_COL] == strain]
        val_rows = splits["val"][splits["val"][STRAIN_COL] == strain]

        y_val = val_rows[Y_COL].to_numpy()
        X_val = X_val_all.loc[val_rows[GENE_COL]].to_numpy()

        # Feature-free baseline: predict this strain's train mean for every gene.
        baseline_mse = ((y_val - train_rows[Y_COL].mean()) ** 2).mean()

        for alpha, model in fits.items():
            mse = ((y_val - model.predict(X_val)) ** 2).mean()
            rows.append({
                STRAIN_COL: strain,
                "alpha": alpha,
                "n_val": len(val_rows),
                "mse": mse,
                "rmse": np.sqrt(mse),
                "r2": 1 - mse / baseline_mse,
            })

    metrics = pd.DataFrame(rows)
    best = metrics.loc[metrics.groupby(STRAIN_COL).mse.idxmin()]
    metrics["selected"] = metrics.index.isin(best.index)

    out_dir = os.path.dirname(args.bundle) or "."
    tag = os.path.basename(args.bundle).replace("models_", "").replace(".joblib", "")
    metrics.to_csv(f"{out_dir}/metrics_{tag}.tsv", sep="\t", index=False)

    # TODO: also save this to a file
    print(f"{tag}: best alpha per strain, scored on val\n")
    print(best.sort_values("r2")
              .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nmean r2 {best.r2.mean():.4f}   reference 0.420")


if __name__ == "__main__":
    main()