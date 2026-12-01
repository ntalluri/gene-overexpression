import itertools
import os
import re
import numpy as np
import pandas as pd

OE_OUT_DIR = "data/oe/prepped"
GENE_OUT_DIR = "data/genes/prepped"
os.makedirs(OE_OUT_DIR, exist_ok=True)
os.makedirs(GENE_OUT_DIR, exist_ok=True)


### PREP OVEREXPRESSION DATA ###

fs = pd.read_csv("data/oe/Fitness_Scores_Imputed.tsv", sep="\t", index_col="UID")
yorf_ids = pd.Series(fs.index.astype(str).str.strip(), name="Feature name")
yorf_ids.to_csv(f"{GENE_OUT_DIR}/yorf_ids.csv", sep="\t", index=False)

# Keep only the fitness score columns
fs = fs.filter(like="_Avg_log2_Fitness_Score")
fs.columns = fs.columns.str.replace("_Avg_log2_Fitness_Score", "")
# print(fs.shape)  # expect 15 columns
fs.to_csv(f"{OE_OUT_DIR}/fitness_scores.csv", sep="\t")

### PREP GENES ###

sgd_columns = [
    "Primary SGDID", "Feature type", "Feature qualifier", "Feature name",
    "Standard gene name", "Alias", "Parent feature name", "Secondary SGDID",
    "Chromosome", "Start_coordinate", "Stop_coordinate", "Strand",
    "Genetic position", "Coordinate version", "Sequence version", "Description",
]
sgd = pd.read_csv(
    "data/genes/SGD_features.tab", sep="\t", header=None, names=sgd_columns, dtype=str
)

# Duplicate YORF ids
dups = yorf_ids[yorf_ids.duplicated(keep=False)].sort_values()
print(f"{yorf_ids.duplicated().sum()} exact duplicates: {dups.tolist()}")

# Are all YORF ids in SGD?
orfs = sgd[sgd["Feature type"] == "CDS"]  # "CDS" is the other option
orf_values = set(orfs.astype(str).stack().str.strip())
missing = yorf_ids[~yorf_ids.isin(orf_values)].tolist()
print(f"Missing YORF ids from SGD after checking if my YORF ids were ORFs {len(yorf_ids) - len(missing)}/{len(yorf_ids)} IDs found; missing: {missing}")
# expect with CDS: 4107/4112 found
#   ['YBR098W-1', 'YDR315C-1', 'YDR315C-2', 'YER007W-1', 'YGL145W-1'] -- technical replicates
# expect with ORF: 4104/4112 found
#   adds 'YER109C', 'YOR031W' (blocked reading frames) and 'YFL056C' (pseudogene); none are dubious
# pseudogene: resembles a functional gene but cannot produce a functional protein
# blocked reading frame: ORF-like region that cannot produce the full-length protein in S288C
#   (premature stop or frameshift), while the intact gene exists in other strains or species

# Pseudogenes and blocked reading frames are separate feature types in SGD,
# not ORF qualifiers, so they are not caught by the "Dubious" filter below.
nonfunctional_types = [] # ["pseudogene", "blocked reading frame"] # we can add back these if we want to remove them, for now we are keeping them
nonfunctional_ids = set(
    sgd.loc[sgd["Feature type"].isin(nonfunctional_types), "Feature name"]
    .astype(str).str.strip()
)

#### Investigating the clone ids (e.g. YBR098W-1)
print("Clone Investigatation")
# Group each "-N" clone with its base ORF
clone_groups = {}
for uid in fs.index.astype(str):
    if re.search(r"-\d+$", uid):
        clone_groups.setdefault(re.sub(r"-\d+$", "", uid), []).append(uid)

rows = []
clone_ids = set()
for base, clones in sorted(clone_groups.items()):
    members = ([base] if base in fs.index else []) + sorted(clones)
    clone_ids.update(members)
    print(f"{base}: {len(members)} rows -> {members}")
    for a, b in itertools.combinations(members, 2):
        pair = fs.loc[[a, b]].T.dropna()
        rows.append({
            "base_ORF": base,
            "id_1": a,
            "id_2": b,
            "n_strains_shared": len(pair),
            "pearson_r": pair[a].corr(pair[b]) if len(pair) > 1 else pd.NA,
            "spearman_r": pair[a].corr(pair[b], method="spearman") if len(pair) > 1 else pd.NA,
        })

clone_corr = pd.DataFrame(rows)
clone_corr.to_csv(f"{GENE_OUT_DIR}/clone_replicate_correlations.csv", sep="\t", index=False)
print(clone_corr.to_string(index=False))

# Null: how well do two unrelated genes correlate in this matrix?
rng = np.random.default_rng(0)
mat = fs.dropna()
idx = rng.choice(len(mat), size=(2000, 2))
for method in ["pearson", "spearman"]:
    null = [mat.iloc[i].corr(mat.iloc[j], method=method) for i, j in idx if i != j]
    print(f"{method} null percentiles (50, 90, 95, 99): {np.percentile(null, [50, 90, 95, 99]).round(3)}")


#### Remove dubious genes, clone IDs, and blocked reading frames/pseudogenes from the yorf id list

print("\nREMOVING GENES")

# Every clone pair falls at or below the null median, so the two copies of an ORF agree
# no better than two unrelated genes do. There is no justified way to pick one or to
# average them, so both copies of each ORF are removed.
pd.Series(sorted(clone_ids), name="Feature name").to_csv(
    f"{GENE_OUT_DIR}/dropped_clone_ids.csv", sep="\t", index=False
)

dubious_ids = set(
    sgd.loc[sgd["Feature qualifier"].fillna("").str.contains("Dubious"), "Feature name"]
    .astype(str).str.strip()
)

is_dubious = yorf_ids.isin(dubious_ids)
is_nonfunctional = yorf_ids.isin(nonfunctional_ids)
is_clone = yorf_ids.isin(clone_ids)
keep = ~is_dubious & ~is_nonfunctional & ~is_clone

yorf_ids[is_dubious].to_csv(f"{GENE_OUT_DIR}/dropped_dubious_yorf_ids.csv", sep="\t", index=False)
yorf_ids[is_nonfunctional].to_csv(
    f"{GENE_OUT_DIR}/dropped_nonfunctional_yorf_ids.csv", sep="\t", index=False
)
yorf_ids[keep].to_csv(f"{GENE_OUT_DIR}/yorf_ids_filtered.csv", sep="\t", index=False)

print(f"{len(yorf_ids[is_dubious])} dubious genes dropped: {yorf_ids[is_dubious].tolist()}")
print(f"{len(clone_ids)} clone IDs dropped: {sorted(clone_ids)}")
print(f"{len(yorf_ids[is_nonfunctional])} pseudogene/blocked dropped: {yorf_ids[is_nonfunctional].tolist()}")

print(f"{is_dubious.sum()} dubious removed, {is_nonfunctional.sum()} pseudogene/blocked removed, "
      f"{is_clone.sum()} clones removed, {keep.sum()} YORF ids remain")


#### Set up long form of OE data ####

# Long format: one row per gene-strain pair
long_fs = fs.reset_index().melt(id_vars="UID", var_name="strain", value_name="fitness_score")
long_fs["UID"] = long_fs["UID"].astype(str).str.strip()

keep_ids = set(yorf_ids[keep])

# Gene-level drops: dubious, clone, pseudogene/blocked. Removed from every strain.
dropped_genes = long_fs[~long_fs["UID"].isin(keep_ids)].drop(columns="fitness_score")
long_fs = long_fs[long_fs["UID"].isin(keep_ids)]

# NaN drops, among the genes that survived the gene-level filter
dropped_NA = long_fs[long_fs["fitness_score"].isna()].drop(columns="fitness_score")
dropped_NA.to_csv(f"{GENE_OUT_DIR}/dropped_nan_pairs.csv", sep="\t", index=False)
long_fs = long_fs.dropna()

# save long format of file (which is filtered)
long_fs.to_csv(f"{OE_OUT_DIR}/long_fitness_scores.csv", sep="\t", index=False)

# create a summary of what was removed
summary = pd.DataFrame({
    "dubious_cloned_pseudogene_blocked": dropped_genes.groupby("strain").size(),
    "NA_scores": dropped_NA.groupby("strain").size(),
    "kept": long_fs.groupby("strain").size(),
}).fillna(0).astype(int)
summary["total_dropped"] = summary["dubious_cloned_pseudogene_blocked"] + summary["NA_scores"]
print(summary)
summary.to_csv(f"{GENE_OUT_DIR}/summary_of_dropped_genes.csv",sep="\t")

na_by_gene = (dropped_NA
              .assign(missing=1)
              .pivot_table(index="UID", columns="strain", values="missing",
                           fill_value=0, aggfunc="max")
              .astype(int))
na_by_gene["n_strains_missing_1_if_missing"] = na_by_gene.sum(axis=1)
na_by_gene = na_by_gene.sort_values("n_strains_missing_1_if_missing", ascending=False)
na_by_gene.to_csv(f"{GENE_OUT_DIR}/NA_genes_by_strain.tsv", sep="\t")

n_strains = long_fs["strain"].nunique()
union = na_by_gene.index
intersect = na_by_gene.index[na_by_gene.n_strains_missing_1_if_missing == n_strains]

print(f"union     {len(union):5d} genes missing in at least one strain")
print(f"intersect {len(intersect):5d} genes missing in all {n_strains} strains")
# print(na_by_gene.n_strains_missing_1_if_missing.value_counts().sort_index())