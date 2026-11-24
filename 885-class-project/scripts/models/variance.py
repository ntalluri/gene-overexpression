"""
Variance decomposition of fitness_score.
- the decomposition half of a two-way ANOVA

    y[g,s] = mu + gene[g] + strain[s] + residual[g,s]

gene      how much better or worse a gene is than average in every strain
strain    how harsh a strain is to every gene
residual  the gene-by-strain term, which gene-level features cannot reach

    python -m scripts.analysis.variance --split random
    - will be the same for --split smart
"""

import argparse
import os

import pandas as pd

SPLIT_DIR = "data/split/prepped"
OUT_DIR = "results"

GENE_COL = "UID"
STRAIN_COL = "strain"
Y_COL = "fitness_score"


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=["random", "smart"], default="random")
    p.add_argument("--out-dir", default=OUT_DIR)
    return p.parse_args()


def load_all_splits(split):
    """
    All three splits concatenated.

    This describes the data, not a model, so nothing is held out and nothing
    leaks. The split only decides which gene set is in play.
    """
    frames = [pd.read_csv(f"{SPLIT_DIR}/{name}_{split}.tsv", sep="\t") for name in ("train", "val", "test")]
    return pd.concat(frames, ignore_index=True).dropna(subset=[Y_COL])


def main():
    args = parse_args()
    df = load_all_splits(args.split)
    
    y = df[Y_COL] # the fitness effect scores
    mu = y.mean() # the grand mean

    # subtracting from the overall mean so the gene and strain effects are a deviation from the grand mean
    gene = df.groupby(GENE_COL)[Y_COL].transform("mean") - mu # The average effect of the genes across all levels of the strain
    strain = df.groupby(STRAIN_COL)[Y_COL].transform("mean") - mu # the average effect of the strains across all levels of the gene
    resid = y - mu - gene - strain # unexplained variation between the strains and genes

    total = y.var(ddof=0)
    overall = pd.DataFrame({
        "component": ["gene", "strain", "residual"],
        "share": [gene.var(ddof=0) / total,
                  strain.var(ddof=0) / total,
                  resid.var(ddof=0) / total],
    })

    # each model is trained per strain, where the strain effect is constant
    # and so is already out of the denominator. The comparable reference is the
    # gene share of within-strain variance, not of total variance.
    gene_share, _, resid_share = overall.share
    reference_r2 = gene_share / (gene_share + resid_share)

    # ------ SAVE ----------------------
    os.makedirs(args.out_dir, exist_ok=True)
    overall.to_csv(f"{args.out_dir}/variance_{args.split}.tsv", sep="\t", index=False)

    print(f"{args.split}: rows {len(df)}, genes {df[GENE_COL].nunique()}, strains {df[STRAIN_COL].nunique()}, total variance of the fitness scores {total:.4f}\n")
    print(overall.to_string(index=False, float_format=lambda v: f"{v:.4f}\n"))
    print(f"reference for per-strain model R2: {reference_r2:.3f}")
    
if __name__ == "__main__":
    main()