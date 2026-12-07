"""
Which features the chosen random forests used.

    python -m scripts.evaluation.forest_feature_importance results/models_forest_random_continuous.joblib

Reads the models forest.py saved and reports feature_importances_, which is the
share of split impurity reduction credited to each feature, averaged over the
trees. It needs the saved models but no refit, since the value is derived from
the trees themselves.

Two views: ranked by the average across strains, and a matrix of each strain's
own top features so a feature that matters in one strain and not the others is
visible rather than averaged away.

Importance is unsigned, so it says a feature was used, not which direction it
pushes fitness. It is also biased toward features with many distinct values, so
a continuous column will tend to outrank a 0/1 annotation for that reason alone.

Writes importance_<tag>.tsv, one row per feature, one column per strain.
"""

import argparse
import os

import pandas as pd
import joblib

STRAIN_COL = "strain"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", help="models_*.joblib written by forest.py")
    parser.add_argument("--top", type=int, default=20,
                        help="features to show, and per strain for the matrix")
    return parser.parse_args()


def main():
    args = parse_args()
    bundle = joblib.load(args.bundle)

    # One column per strain, one row per feature.
    importance = pd.DataFrame(
        {strain: forest.feature_importances_
         for strain, forest in sorted(bundle["models"].items())},
        index=bundle["columns"]).rename_axis("feature")
    strains = list(importance.columns)

    out_dir = os.path.dirname(args.bundle) or "."
    tag = os.path.basename(args.bundle).replace("models_", "").replace(".joblib", "")
    importance.to_csv(f"{out_dir}/importance_{tag}.tsv", sep="\t")

    print(f"{tag}: {len(importance)} features, {len(strains)} strains\n")

    # ------- across strains ----------------------------------------------
    # Mean importance, plus how many strains rank the feature in their own top
    # list, so one strain with an extreme value cannot carry the ranking.
    ranked_per_strain = importance.rank(ascending=False)
    across_strains = pd.DataFrame({
        "mean": importance.mean(axis=1),
        "max": importance.max(axis=1),
        f"strains_in_top{args.top}": (ranked_per_strain <= args.top).sum(axis=1),
    }).sort_values("mean", ascending=False)

    print(f"across strains, top {args.top} by mean importance")
    print(across_strains.head(args.top)
          .to_string(float_format=lambda value: f"{value:.5f}"))

    # ------- per strain ---------------------------------------------------
    # The union of every strain's top features, as a matrix. A row that is flat
    # across the columns is a shared signal; a row with one large entry is a
    # strain-specific one.
    top_features = set()
    for strain in strains:
        top_features.update(importance[strain].nlargest(args.top).index)
    per_strain = importance.loc[
        [feature for feature in across_strains.index if feature in top_features]]

    print(f"\nper strain, the union of each strain's top {args.top} "
          f"({len(per_strain)} features), ordered by mean")
    print(per_strain.to_string(float_format=lambda value: f"{value:.4f}"))

    print(f"\nwrote {out_dir}/importance_{tag}.tsv")


if __name__ == "__main__":
    main()