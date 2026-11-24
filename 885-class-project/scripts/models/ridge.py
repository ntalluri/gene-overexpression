"""
Per-strain ridge regression: gene features -> fitness_score.

One model per strain, fit on the train genes that strain actually measured.

Features are per gene, so a gene's feature row is identical across strains;
only the target values and the gene subsets change.

Predictions are written to disk so a new metric does not require refitting.

example command to run: 

python -m scripts.models.ridge --split random (or smart) --data categorical continuous (must include one feature type)
"""

import argparse
import os

import numpy as np
import pandas as pd

from functools import partial
import joblib

from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error # TODO make this just a seperate script to run the metrics on the predictions that are saved

from scripts.features.categorical_features import CategoricalFeatures
from scripts.features.continuous_features import ContinuousFeatures
# TODO add the rna-seq data

SPLIT_DIR = "data/split/prepped"
OUT_DIR = "results"

GENE_COL = "UID"
STRAIN_COL = "strain"
Y_COL = "fitness_score"

# Ridge penalty grid. One alpha is chosen per strain by val MSE.
ALPHAS = np.logspace(1, 6, 25)

# Add the next data type here. The key is what --data accepts, the string is
# its --help line.
BLOCKS = {
    "categorical": (partial(CategoricalFeatures, add_indicator=True, fill_value=0.0),  
                    "0/1 annotation indicators (GO terms, RBP targets, "
                    "regulator targets), NaN filled as 0"),
    
    "continuous": (ContinuousFeatures,
                   "per-gene measurements and sequence properties (abundances, "
                   "half-lives, lengths, composition), median-filled and "
                   "standardized on train"),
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
    data = list(dict.fromkeys(args.data))  # dedupe if multiple of the same data type is added to the command line
    splits = load_splits(args.split)

     # ------- DATA -----------------------------------------------------------------------
    # Setting up data: fit on train genes only, then transform every split with those numbers.

    # Learn each block's train statistics: medians and scales for continuous,
    # which columns get a missing-indicator for categorical.
    blocks = [BLOCKS[name][0]().fit(splits["train"]) for name in data]

    # Two tables shouldn't contribute the same column name, or concat would
    # produce duplicates and the model would index the wrong weight.
    names = [c for b in blocks for c in b.feature_names()]
    assert len(names) == len(set(names)), "feature tables share a column name"

    X = {}
    # the feature data can be more than just one set of features (could be all of them)
    for name, df in splits.items():
        # Features are per gene, so one row per gene is enough.
        genes = pd.DataFrame({GENE_COL: df[GENE_COL].drop_duplicates()})
        # Transform with the train numbers learned above, never this split's own.
        X[name] = pd.concat([b.transform(genes) for b in blocks], axis=1)



    # ------- MODELS ------------------------------------------------------
    # One ridge model per strain per alpha. Nothing is selected and nothing is
    # predicted here. Prediction and alpha selection happen in a later script,
    # reading the bundle this one writes.

    models = {}
    for strain in sorted(splits["train"][STRAIN_COL].unique()):
        train_split = splits["train"][splits["train"][STRAIN_COL] == strain]

        X_train = X["train"].loc[train_split[GENE_COL]].to_numpy()
        y_train = train_split[Y_COL].to_numpy()

        models[strain] = {a: Ridge(alpha=a).fit(X_train, y_train) for a in ALPHAS}
        print(f"{strain:10s} n_train={len(train_split):5d} "
              f"n_features={X_train.shape[1]:5d}")


    # ------- SAVE --------------------------------------------------------
    os.makedirs(args.out_dir, exist_ok=True)
    tag = f"ridge_{args.split}_{'-'.join(data)}"

    joblib.dump(
        {
            "models": models,                     # {strain: {alpha: Ridge}}
            "blocks": blocks,                     # fitted, hold the train statistics
            "columns": list(X["train"].columns),  # column order the weights assume
            "alphas": list(ALPHAS),
            "args": vars(args),                   # which split and data this was
        },
        f"{args.out_dir}/models_{tag}.joblib",
        compress=3,
    )
    print(f"wrote {args.out_dir}/models_{tag}.joblib")

    # # ------- MODELS -----------------------------------------------------------------------
    # # making a model per strain

    # preds, coefs = [], {}
    # for strain in sorted(splits["train"][STRAIN_COL].unique()):
        
    #     train_split =  splits["train"][splits["train"][STRAIN_COL] == strain]
    #     validation_split = splits["val"][splits["val"][STRAIN_COL] == strain]

    #     X_train = X["train"].loc[train_split[GENE_COL]].to_numpy()
    #     y_train = train_split[Y_COL].to_numpy()


    #     X_validation = X["val"].loc[validation_split[GENE_COL]].to_numpy()
    #     y_validation = validation_split[Y_COL].to_numpy()

    #     # Fit every alpha once
    #     fits = {a: Ridge(alpha=a).fit(X_train, y_train) for a in ALPHAS}

    #     for a in ALPHAS:
    #         val_curve.append(pd.DataFrame({
    #             GENE_COL: validation_split[GENE_COL].to_numpy(),
    #             STRAIN_COL: strain,
    #             "alpha": a,
    #             "y_true": y_validation,
    #             "y_pred": fits[a].predict(X_validation),
    #         }))

    #     exit()



    # preds = pd.concat(preds, ignore_index=True)

    # # TODO save the predictions and weights and models despite the best alpha?
    # os.makedirs(args.out_dir, exist_ok=True)
    # tag = f"{args.split}_{'-'.join(data)}"
    # preds.to_csv(f"{args.out_dir}/predictions_{tag}.tsv", sep="\t", index=False)
    # pd.DataFrame(coefs, index=X["train"].columns).to_csv(
    #     f"{args.out_dir}/coefficients_{tag}.tsv", sep="\t")

   
if __name__ == "__main__":
    main()