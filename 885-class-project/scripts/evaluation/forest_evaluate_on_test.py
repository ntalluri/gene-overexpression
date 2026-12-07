"""
Score the chosen random forests on the test split.

    python -m scripts.evaluation.forest_evaluate results/models_forest_random_rnaseq.joblib

forest.py already picked one model per strain using val. Nothing is selected
here and nothing is refit. The bundle records which split and which feature
tables it was trained on, so the matching test set and the same fitted feature
blocks are used without being named again.

Writes, next to the bundle:
    predictions_<tag>_test.tsv.gz   one row per gene and strain
    metrics_<tag>_test.tsv          n, mse, rmse, r2 per strain
"""

import argparse
import os

import pandas as pd
import joblib

from scripts.models.forest import load_splits, score, GENE_COL, STRAIN_COL, Y_COL


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", help="models_*.joblib written by forest.py")
    parser.add_argument("--out-dir", default=None,
                        help="where to write, defaults to the bundle's folder")
    return parser.parse_args()


def main():
    args = parse_args()

    bundle = joblib.load(args.bundle)
    trained_on_split = bundle["args"]["split"]
    trained_on_data = bundle["args"]["data"]
    print(f"{len(bundle['models'])} forests, "
          f"{len(bundle['columns'])} features, "
          f"trained on the {trained_on_split} split with {trained_on_data}")

    # The test rows for the split this bundle was trained on, so a model is
    # never scored against genes from a different split.
    test_rows = load_splits(trained_on_split)["test"]
    print(f"test rows {len(test_rows)}, genes {test_rows[GENE_COL].nunique()}")

    # Same feature blocks the models were fit with, so the columns line up and
    # no train statistic is recomputed.
    test_features = pd.concat([block.transform(test_rows)
                               for block in bundle["blocks"]], axis=1)
    assert list(test_features.columns) == bundle["columns"], \
        "feature columns changed since the models were fit"
    assert len(test_features) == len(test_rows), \
        f"{len(test_features)} feature rows for {len(test_rows)} test rows"

    test_feature_array = test_features.to_numpy()
    test_fitness = test_rows[Y_COL].to_numpy()
    test_genes = test_rows[GENE_COL].to_numpy()

    # Each strain's rows go to that strain's own forest.
    predictions_by_strain = []
    for strain, forest in sorted(bundle["models"].items()):
        strain_mask = (test_rows[STRAIN_COL] == strain).to_numpy()
        predictions_by_strain.append(pd.DataFrame({
            GENE_COL: test_genes[strain_mask],
            STRAIN_COL: strain,
            "param_id": bundle["chosen"][strain],
            "y_true": test_fitness[strain_mask],
            "y_pred": forest.predict(test_feature_array[strain_mask]),
        }))
    predictions = pd.concat(predictions_by_strain, ignore_index=True)

    metrics = (predictions.groupby(STRAIN_COL)
               .apply(score, include_groups=False)
               .reset_index()
               .astype({"n": int}))
    metrics["param_id"] = metrics[STRAIN_COL].map(bundle["chosen"])

    out_dir = args.out_dir or os.path.dirname(args.bundle) or "."
    tag = os.path.basename(args.bundle).replace("models_", "").replace(".joblib", "")
    os.makedirs(out_dir, exist_ok=True)
    predictions.to_csv(f"{out_dir}/predictions_{tag}_test.tsv.gz",
                       sep="\t", index=False)
    metrics.to_csv(f"{out_dir}/metrics_{tag}_test.tsv", sep="\t", index=False)

    print(f"\n{tag}: test, scored at the model val chose\n")
    print(metrics.sort_values("r2")
          .to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nmean r2 {metrics.r2.mean():.4f}")
    print(f"\nwrote {out_dir}/predictions_{tag}_test.tsv.gz")
    print(f"wrote {out_dir}/metrics_{tag}_test.tsv")


if __name__ == "__main__":
    main()