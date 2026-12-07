"""
Which features the chosen ridge models lean on.

    python -m scripts.evaluation.ridge_feature_importance results/models_ridge_random_categorical.joblib

Reports coef_ multiplied by the feature's train standard deviation, which is
the change in predicted fitness for a one-sd change in that feature. The raw
coefficient is per unit of the feature, and your blocks are on different scales
(0/1 annotations, standardized measurements, log2 ratios), so raw coefficients
would rank features by their units rather than their contribution.

The value is signed, so it says which direction a feature pushes fitness, which
is something the forest's impurity importance cannot tell you.

Two views: ranked by the average magnitude across strains, and a matrix of each
strain's own top features so a feature that matters in one strain and not the
others is visible rather than averaged away.

Writes importance_<tag>.tsv, one row per feature, one column per strain.
"""

import argparse
import os

import pandas as pd
import joblib

from scripts.models.ridge import load_splits, STRAIN_COL


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", help="models_*.joblib written by ridge.py")
    parser.add_argument("--top", type=int, default=20,
                        help="features to show, and per strain for the matrix")
    return parser.parse_args()


def main():
    args = parse_args()
    bundle = joblib.load(args.bundle)

    # Train feature spread, so coefficients become per-sd effects and are
    # comparable across blocks.
    train_rows = load_splits(bundle["args"]["split"])["train"]
    train_features = pd.concat([block.transform(train_rows)
                                for block in bundle["blocks"]], axis=1)
    assert list(train_features.columns) == bundle["columns"], \
        "feature columns changed since the models were fit"
    train_spread = train_features.std(ddof=0).to_numpy()

    # One column per strain, one row per feature.
    importance = pd.DataFrame(
        {strain: model.coef_ * train_spread
         for strain, model in sorted(bundle["models"].items())},
        index=bundle["columns"]).rename_axis("feature")
    strains = list(importance.columns)

    out_dir = os.path.dirname(args.bundle) or "."
    tag = os.path.basename(args.bundle).replace("models_", "").replace(".joblib", "")
    importance.to_csv(f"{out_dir}/importance_{tag}.tsv", sep="\t")

    print(f"{tag}: {len(importance)} features, {len(strains)} strains\n")

    # ------- across strains ----------------------------------------------
    # mean keeps the sign, so a feature that pushes opposite ways in different
    # strains has a large mean_abs and a small mean. mean_abs is what ranks.
    ranked_per_strain = importance.abs().rank(ascending=False)
    across_strains = pd.DataFrame({
        "mean": importance.mean(axis=1),
        "mean_abs": importance.abs().mean(axis=1),
        f"strains_in_top{args.top}": (ranked_per_strain <= args.top).sum(axis=1),
    }).sort_values("mean_abs", ascending=False)

    print(f"across strains, top {args.top} by mean magnitude")
    print(across_strains.head(args.top)
          .to_string(float_format=lambda value: f"{value:+.5f}"))

    # ------- per strain ---------------------------------------------------
    # The union of every strain's largest weights. A row that is flat across
    # the columns is a shared effect; a row that flips sign is strain-specific.
    top_features = set()
    for strain in strains:
        top_features.update(importance[strain].abs().nlargest(args.top).index)
    per_strain = importance.loc[
        [feature for feature in across_strains.index if feature in top_features]]

    print(f"\nper strain, the union of each strain's top {args.top} "
          f"({len(per_strain)} features), ordered by mean magnitude")
    print(per_strain.to_string(float_format=lambda value: f"{value:+.4f}"))

    print(f"\nwrote {out_dir}/importance_{tag}.tsv")


if __name__ == "__main__":
    main()