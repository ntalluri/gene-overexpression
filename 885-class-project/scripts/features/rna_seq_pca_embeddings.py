"""
Turn the RNA-seq data into PCA gene embeddings.

Source: Supplementary file 5, tab 2 of Robinson et al. 2021 (eLife 70564).
Each cell is the average log2(expression ratio) of that gene in that strain
versus the mean of all 15 strains, from edgeR, with an FDR beside it.

This is native expression measured in YPD, not the overexpression experiment,
so using it to predict OE fitness is a feature, not a leak.

Two embeddings are written:

  gene_pca.tsv         one row per gene. PCA of the gene's 15-strain logFC
                       profile. Constant across strains, so on its own it can
                       only explain a gene's average effect, not a
                       strain-specific one.

  gene_strain_pca.tsv  one row per gene-strain pair, matching the fitness long
                       format. The gene embedding plus that strain's own logFC,
                       which is what carries the strain-specific signal.

PCA is fit on train genes only, so the components are regenerated per split.
Fitting on all genes would let held-out genes shape the feature space, which
under a cold-gene split is the thing the split exists to prevent.

Usage:
  python make_expression_features.py --split random
  python make_expression_features.py --split smart --n-components 10
"""

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

RNASEQ = "data/rnaseq/elife-70564-supp5-v2.xlsx"
SHEET = "EdgeR_Normalized_Data"
FDR_CUTOFF = 0.05

parser = argparse.ArgumentParser()
parser.add_argument("--split", choices=["random", "smart"], required=True)
parser.add_argument("--n-components", type=int, default=10)
parser.add_argument("--scale", action="store_true",
                    help="divide each strain column by its sd before PCA; "
                         "off by default since every column is already in log2 units")
args = parser.parse_args()

SPLIT_DIR = f"data/split/{args.split}"
OUT_DIR = f"data/features/{args.split}"
os.makedirs(OUT_DIR, exist_ok=True)


# ---------------------------------------------------------------- load
expr = pd.read_excel(RNASEQ, sheet_name=SHEET)
logfc_cols = [c for c in expr.columns if c.endswith("_logFC")]
fdr_cols = [c for c in expr.columns if c.endswith("_FDR")]
strains = [c[: -len("_logFC")] for c in logfc_cols]

logfc = expr.set_index("Gene")[logfc_cols]
logfc.columns = strains
fdr = expr.set_index("Gene")[fdr_cols]
fdr.columns = strains

splits = {s: pd.read_csv(f"{SPLIT_DIR}/{s}.tsv", sep="\t")
          for s in ("train", "val", "test")}
genes = {s: df["UID"].drop_duplicates().to_numpy() for s, df in splits.items()}

# Each row is already centred on the mean of all strains, so the embedding
# describes how a gene's expression varies across backgrounds. It carries no
# information about the gene's absolute expression level; that would have to
# come from tab 1 of the same file.
print(f"split = {args.split}")
print(f"expression table: {logfc.shape[0]} genes x {len(strains)} strains")
for s in ("train", "val", "test"):
    n = len(genes[s])
    covered = np.isin(genes[s], logfc.index).sum()
    print(f"  {s:5s} {n:5d} genes  {covered:5d} with expression  "
          f"{n - covered:4d} without")

# Genes with no RNA-seq row get logFC 0 in every strain, which reads as "same
# as the average strain", and are flagged so a model can learn that the feature
# is absent rather than treating the zeros as a measurement.
all_genes = np.concatenate([genes[s] for s in ("train", "val", "test")])
has_expression = pd.Series(np.isin(all_genes, logfc.index), index=all_genes)
X = logfc.reindex(all_genes).fillna(0.0)


# ---------------------------------------------------------------- PCA
X_train = X.loc[genes["train"]].to_numpy()

if args.scale:
    sd = X_train.std(axis=0)
    sd[sd == 0] = 1.0
else:
    sd = np.ones(X_train.shape[1])

n_components = min(args.n_components, len(strains), len(genes["train"]))
pca = PCA(n_components=n_components, random_state=0)
pca.fit(X_train / sd)  # PCA centres the columns itself, using train means

evr = pca.explained_variance_ratio_
print(f"\nPCA fit on {len(genes['train'])} train genes, "
      f"{n_components} components")
print("  explained variance ratio:",
      " ".join(f"{v:.3f}" for v in evr))
print(f"  cumulative: {evr.sum():.3f}")

pc_cols = [f"expr_pc{i + 1}" for i in range(n_components)]
Z = pd.DataFrame(pca.transform(X.to_numpy() / sd), index=all_genes, columns=pc_cols)

# How much each strain loads on each component. PC1 is usually the split
# between strain groups that differ most in overall transcriptome.
loadings = pd.DataFrame(pca.components_.T, index=strains, columns=pc_cols)
print("\nstrain loadings (first 3 components)")
print(loadings.iloc[:, :3].round(3).to_string())


# ------------------------------------------------- gene-level embedding
split_of = pd.concat([pd.Series(s, index=genes[s]) for s in splits])

gene_level = Z.copy()
gene_level.insert(0, "Split", split_of.reindex(all_genes).to_numpy())
gene_level.insert(0, "UID", all_genes)
gene_level["has_expression"] = has_expression.reindex(all_genes).to_numpy().astype(int)
# Spread of a gene's expression across backgrounds. A gene that is flat across
# strains cannot explain a strain-specific fitness effect.
gene_level["expr_sd"] = X.to_numpy().std(axis=1)
gene_level["expr_max_abs"] = np.abs(X.to_numpy()).max(axis=1)
gene_level["n_de_strains"] = (
    fdr.reindex(all_genes).lt(FDR_CUTOFF).sum(axis=1).fillna(0).to_numpy().astype(int)
)
gene_level = gene_level.reset_index(drop=True)
gene_level.to_csv(f"{OUT_DIR}/gene_pca.tsv", sep="\t", index=False)


# ------------------------------------------- gene x strain embedding
# One row per gene-strain pair, aligned to the fitness long format. The gene
# PCs repeat across a gene's 15 rows; expr_logfc and expr_is_de are what vary.
long = pd.concat(splits.values(), ignore_index=True)[["UID", "strain", "Split"]]

logfc_long = X.stack().rename("expr_logfc")
logfc_long.index.names = ["UID", "strain"]
fdr_long = fdr.reindex(all_genes).stack().rename("expr_fdr")
fdr_long.index.names = ["UID", "strain"]

gene_strain = (long
               .merge(logfc_long.reset_index().drop_duplicates(["UID", "strain"]),
                      on=["UID", "strain"], how="left")
               .merge(fdr_long.reset_index().drop_duplicates(["UID", "strain"]),
                      on=["UID", "strain"], how="left"))
gene_strain["expr_logfc"] = gene_strain["expr_logfc"].fillna(0.0)
gene_strain["expr_is_de"] = (gene_strain["expr_fdr"] < FDR_CUTOFF).astype(int)
gene_strain = gene_strain.drop(columns="expr_fdr")
gene_strain = gene_strain.merge(
    gene_level[["UID", "has_expression", "expr_sd"] + pc_cols], on="UID", how="left")
gene_strain.to_csv(f"{OUT_DIR}/gene_strain_pca.tsv", sep="\t", index=False)


# ---------------------------------------------------------------- checks
assert len(gene_level) == len(all_genes)
assert gene_level["UID"].is_unique
assert len(gene_strain) == sum(len(df) for df in splits.values())
assert not gene_strain[pc_cols].isna().any().any()
assert gene_strain.groupby("UID")[pc_cols[0]].nunique().max() == 1  # PCs are per gene

print(f"\nwrote {OUT_DIR}/gene_pca.tsv         {gene_level.shape}")
print(f"wrote {OUT_DIR}/gene_strain_pca.tsv  {gene_strain.shape}")
print()
print(gene_level.head(5).round(3).to_string(index=False))
print()
print(gene_strain.head(5).round(3).to_string(index=False))