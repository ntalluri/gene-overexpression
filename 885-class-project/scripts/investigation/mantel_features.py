"""
Spearman Mantel test: do genes that are close in feature space have close
fitness effect scores?

For one feature block and one strain, the test builds two distance matrices
over the same genes. The first holds distances in feature space. The second
holds the absolute difference in measured fitness effect score. Spearman
correlation between the two, taken over every gene pair, is the statistic. The
null distribution comes from permuting gene labels on the score matrix, which
is what keeps the non-independence of overlapping pairs from inflating the
p-value.

Missing values are filled by each block's own default, which is 0 for the
categorical block and the train median for the continuous and RNA-seq blocks.
The missing__ indicator columns are dropped, so genes do not come out close
together merely because the same measurements are absent for both.

The target is the MEASURED score, not the model predictions. Correlating
feature distance against ridge prediction distance is close to circular: a
ridge prediction is a linear function of the features, so the distance between
two predictions is a projection of the distance between their feature vectors
and the correlation is positive by construction. That version measures the
smoothness of the model, not whether the features carry phenotype.

Cost note: the statistic is over every pair, so the gene count drives
everything. 1,500 genes is 1.1 million pairs. The rank transform is applied
once and each permutation reuses it, since permuting labels reorders which
pairs are compared without changing the multiset of distances.

example command to run:

python -m scripts.investigation.mantel_features --data categorical continuous rnaseq
"""

import argparse
import os
import time

from functools import partial

import numpy as np
import pandas as pd

from scipy.spatial.distance import pdist, squareform
from scipy.stats import rankdata

from scripts.features.categorical_features import CategoricalFeatures
from scripts.features.continuous_features import ContinuousFeatures
from scripts.features.rna_seq_features import RnaSeqFeatures

SPLIT_DIR = "data/split/prepped"
OUT_DIR = "results/mantel"

GENE_COL = "UID"
STRAIN_COL = "strain"
Y_COL = "fitness_score"

BLOCKS = {
    "categorical": partial(CategoricalFeatures, add_indicator=True,
                           fill_value=0.0),
    "continuous": partial(ContinuousFeatures, add_indicator=True, fill="median",
                          standardize=True),
    "rnaseq": partial(RnaSeqFeatures, add_indicator=True, fill="median",
                      standardize=False),
}

# The RNA-seq block is the only one whose value depends on the strain, so its
# feature distances have to be rebuilt inside each strain.
PER_STRAIN_BLOCKS = {"rnaseq"}


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=["random", "smart"], default="random",
                        help="only decides which genes supply the fill and "
                             "scaling statistics; the test itself uses every "
                             "gene")
    parser.add_argument("--data", nargs="+", default=sorted(BLOCKS),
                        choices=sorted(BLOCKS))
    parser.add_argument("--out-dir", default=OUT_DIR)
    parser.add_argument("--metric", default="euclidean",
                        help="scipy pdist metric for the feature distances. "
                             "euclidean on the 0/1 categorical block reduces to "
                             "the square root of Hamming distance, so pass "
                             "jaccard there if you want shared annotations to "
                             "count rather than annotation count")
    parser.add_argument("--max-genes", type=int, default=1500,
                        help="genes sampled per strain. Pairs grow with the "
                             "square of this, so 1500 is already 1.1M pairs")
    parser.add_argument("--permutations", type=int, default=999)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_splits(split):
    return {name: pd.read_csv(os.path.join(SPLIT_DIR, f"{name}_{split}.tsv"),
                              sep="\t")
            for name in ("train", "val", "test")}


def drop_indicators(frame):
    keep = [column for column in frame.columns
            if not str(column).startswith("missing__")]
    return frame[keep]


def rank_matrix(condensed):
    """
    Square matrix holding the rank of every pairwise distance.

    Ranking happens once, on the condensed vector, then squareform puts the
    ranks back where the pairs are. Permuting gene labels later reorders which
    pairs are read out, and the multiset of ranks in the upper triangle is
    unchanged, so the rank transform never has to be redone.
    """
    return squareform(rankdata(condensed))


def spearman_mantel(features, y, permutations, rng, metric):
    """
    Spearman correlation of feature distance against score distance.

    Returns the observed rho and a one-sided permutation p-value. One sided
    because the hypothesis has a direction: genes close in feature space should
    have close scores, which makes the two distance matrices positively
    related.
    """
    n = len(y)
    rows, cols = np.triu_indices(n, k=1)

    feature_ranks = rankdata(pdist(features, metric=metric))
    score_rank_matrix = rank_matrix(pdist(y.reshape(-1, 1), metric="euclidean"))

    # Pearson on ranks is Spearman. Centering and scaling the feature side once
    # is safe because only the score side moves under permutation, and the
    # score side keeps its mean and norm for the reason given in rank_matrix.
    x = feature_ranks - feature_ranks.mean()
    x /= np.linalg.norm(x)

    def correlate(order):
        values = score_rank_matrix[order[rows], order[cols]]
        values = values - values.mean()
        return float(x @ values / np.linalg.norm(values))

    identity = np.arange(n)
    observed = correlate(identity)

    null = np.empty(permutations)
    for index in range(permutations):
        null[index] = correlate(rng.permutation(n))

    pvalue = (np.sum(null >= observed) + 1) / (permutations + 1)
    return observed, pvalue, null


def main():
    args = parse_args()
    data = list(dict.fromkeys(args.data))
    splits = load_splits(args.split)
    os.makedirs(args.out_dir, exist_ok=True)

    long_frame = pd.concat(splits.values(), ignore_index=True)
    strains = sorted(long_frame[STRAIN_COL].unique())
    genes = long_frame.drop_duplicates(subset=[GENE_COL]).reset_index(drop=True)

    rows = []
    for name in data:
        block = BLOCKS[name]().fit(splits["train"])

        # Gene level blocks hold one vector per gene, so their feature matrix is
        # built once and every strain indexes into it.
        gene_features = None
        if name not in PER_STRAIN_BLOCKS:
            gene_features = drop_indicators(block.transform(genes))
            gene_features = gene_features.to_numpy(dtype=np.float32)
            position = pd.Series(np.arange(len(genes)), index=genes[GENE_COL])

        for strain in strains:
            started = time.time()
            rng = np.random.default_rng(args.seed)
            inside = long_frame[long_frame[STRAIN_COL] == strain]

            take = np.arange(len(inside))
            if len(inside) > args.max_genes:
                take = rng.choice(len(inside), args.max_genes, replace=False)
                take.sort()
            sampled = inside.iloc[take]

            if name in PER_STRAIN_BLOCKS:
                features = drop_indicators(block.transform(sampled))
                features = features.to_numpy(dtype=np.float32)
            else:
                features = gene_features[
                    position.reindex(sampled[GENE_COL]).to_numpy()]

            y = sampled[Y_COL].to_numpy(dtype=np.float64)
            observed, pvalue, null = spearman_mantel(
                features, y, args.permutations, rng, args.metric)

            rows.append({"block": name, STRAIN_COL: strain, "n_genes": len(y),
                         "n_pairs": len(y) * (len(y) - 1) // 2,
                         "n_features": features.shape[1],
                         "metric": args.metric, "rho": observed,
                         "p_perm": pvalue, "null_mean": null.mean(),
                         "null_sd": null.std(ddof=1),
                         "z": (observed - null.mean()) / null.std(ddof=1),
                         "permutations": args.permutations})

            print(f"{name:12s} {strain:10s} n={len(y):5d} "
                  f"rho {observed:+.4f}  p {pvalue:.4f}  "
                  f"{time.time() - started:.0f}s", flush=True)

    table = pd.DataFrame(rows)
    table_path = os.path.join(args.out_dir, "mantel_scores.tsv")
    table.to_csv(table_path, sep="\t", index=False, float_format="%.5f")
    print(f"\nwrote {table_path}\n")

    summary = table.groupby("block")[["rho", "z", "p_perm"]].median()
    print(f"median over {len(strains)} strains")
    print(summary.to_string(float_format="%.4f"))


if __name__ == "__main__":
    main()