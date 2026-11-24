"""
Gene annotation features from the curated continuous table. data/genes/features/Features_continous_Table.csv

The table has one row per gene and 138 columns of per-gene measurements and
sequence properties: mRNA and protein abundance across conditions, half-lives,
degradation and synthesis rates, length and molecular weight, codon bias,
amino acid composition, disorder and secondary structure predictions,
interaction and complex counts, conservation.

Columns are on different scales and in different units, from minutes to
Daltons to fractions.
"""


import numpy as np
import pandas as pd

FEATURES = "data/genes/features/Features_continous_Table.csv"
TABLE_GENE_COL = "gene"
GENE_COL = "UID"


def load_table(path=FEATURES):
    # load the table using pandas
    table = pd.read_csv(path).set_index(TABLE_GENE_COL)

    # make sure that gene rows are not duplicated
    assert table.index.is_unique, "annotation table has duplicate gene rows"

    # Strings and stray text would coerce to NaN and then be imputed as if the
    # study never scored the gene. Catch them instead of silently losing them.
    numeric = table.apply(pd.to_numeric, errors="coerce")
    bad_type = numeric.isna() & table.notna()
    cols = table.columns[bad_type.any(axis=0)]
    assert len(cols) == 0, (
        f"{int(bad_type.to_numpy().sum())} non-numeric cells in {len(cols)} columns, "
        f"first {cols[0]!r} = {table.loc[bad_type[cols[0]], cols[0]].iloc[0]!r}")

    # Every remaining value must be 0, 1 or NaN. An int8 cast would silently
    # truncate a continuous column.
    bad_value = ~numeric.isin([0, 1]) & numeric.notna()
    cols = numeric.columns[bad_value.any(axis=0)]
    assert len(cols) == 0, (
        f"{int(bad_value.to_numpy().sum())} cells are not 0/1 in {len(cols)} columns, "
        f"first {cols[0]!r} = {numeric.loc[bad_value[cols[0]], cols[0]].iloc[0]!r}")

    return numeric



class ContinuousFeatures:
    """
    Continuous gene features.

    Columns are on wildly different scales (minutes, Daltons, fractions), so
    they are standardized: NaN -> train median, then (x - train mean) / train sd.
    All statistics come from train only.
    """

    def __init__(self):
        self.table = load_table()

    def fit(self, train):
        # TODO: Add in a val_missing_category for each features with 1 0s to deal with NaNs
        genes = train[GENE_COL].drop_duplicates()
        rows = self.table.reindex(genes)

        self.keep = list(rows.columns)
        # All-NaN-in-train columns get median 0; they end up constant, not NaN.
        self.median = rows.median(axis=0).fillna(0.0)

        filled = rows.fillna(self.median)
        self.mean = filled.mean(axis=0)
        self.std = filled.std(axis=0, ddof=0).replace(0.0, 1.0)
        return self

    def transform(self, df):
        """One row per row of df, in order, indexed by gene."""
        rows = self.table.reindex(df[GENE_COL])[self.keep]
        out = ((rows.fillna(self.median) - self.mean) / self.std).astype(np.float32)
        out.index = df[GENE_COL].to_numpy()
        # print(out)
        return out

    def feature_names(self):
        return list(self.keep)

    def missing_genes(self, df):
        """Genes in df with no row in the feature table."""
        genes = df[GENE_COL].drop_duplicates()
        return genes[~genes.isin(self.table.index)].to_numpy()