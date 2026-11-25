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
    table = pd.read_csv(path).set_index(TABLE_GENE_COL)

    # make sure that gene rows are not duplicated
    assert table.index.is_unique, "feature table has duplicate gene rows"

    # Every cell must be a number or empty. Coercing silently would turn a
    # stray string into a NaN, and then into an imputed median, with no sign
    # that a value was lost.
    coerced = table.apply(pd.to_numeric, errors="coerce")
    bad = coerced.isna() & table.notna()
    if bad.to_numpy().any():
        cols = table.columns[bad.any(axis=0)]
        examples = {c: table.loc[bad[c], c].unique()[:3].tolist() for c in cols[:5]}
        raise AssertionError(
            f"non-numeric cells in {len(cols)} of {table.shape[1]} columns: {examples}")

    # A column measured for no gene carries no information, and median or mean
    # imputation cannot fill it, since the statistic is itself NaN.
    empty = coerced.columns[coerced.isna().all(axis=0)]
    assert len(empty) == 0, \
        f"{len(empty)} columns have no values at all: {list(empty[:10])}"

    return coerced
class ContinuousFeatures:
    """
    Continuous gene features.

    add_indicator  append one 0/1 missing__<column> flag per feature column
    fill           None leaves NaN in place, for models that handle missing
                   values natively. "median" or "mean" imputes with that train
                   statistic, which after centering puts an unmeasured gene at
                   0 for that column.
    standardize    (x - train mean) / train sd, so columns on different scales
                   and units become comparable. Required before ridge.

    Every statistic comes from train genes only. Indicator columns are not
    standardized.
    """

    def __init__(self, add_indicator=True, fill="median", standardize=True):
        assert fill in (None, "median", "mean"), f"unknown fill: {fill}"
        
        self.table = load_table()
        self.add_indicator = add_indicator
        self.fill = fill
        self.standardize = standardize

    def fit(self, train):
        """
        Record the feature columns and the train statistics they need.
        """
        genes = train[GENE_COL].drop_duplicates()
        rows = self.table.reindex(genes)

        self.keep = list(rows.columns)
        self.indicators = list(rows.columns) if self.add_indicator else []

        if self.fill is None:
            # NaN stays NaN
            # Nothing is substituted for it anywhere
            self.fill_stat = None
            base = rows
        else:
            self.fill_stat = getattr(rows, self.fill)(axis=0) # will use median or mean

            # load_table rules out columns empty across all genes. A column can
            # still be empty among train genes only, and its statistic would be
            # NaN, so fillna would quietly leave the column NaN
            assert self.fill_stat.notna().all(), f"no train values for: {list(self.fill_stat.index[self.fill_stat.isna()])}"
            
            base = rows.fillna(self.fill_stat)

        # Centre and scale on the data as the model will see it. Pandas should skip
        # NaN, so with fill=None these are statistics over measured values only
        self.mean = base.mean(axis=0)
        self.std = base.std(axis=0, ddof=0).replace(0.0, 1.0)

        return self

    def transform(self, df):
        """
        One row per row of df, in order, indexed by gene.
        """

        # keep the rows for that specific split (train/val/test split)
        rows = self.table.reindex(df[GENE_COL])

        out = rows[self.keep]
        if self.fill is not None:
            out = out.fillna(self.fill_stat)
        if self.standardize:
            out = (out - self.mean) / self.std
        out = out.astype(np.float32)

        if self.indicators:
            ind = pd.DataFrame(
                rows[self.indicators].isna().to_numpy(np.float32),
                index=out.index,
                columns=[f"missing__{c}" for c in self.indicators],
            )
            out = pd.concat([out, ind], axis=1)

        return out

    def feature_names(self):
        return self.keep + [f"missing__{c}" for c in self.indicators]

    def missing_features(self, df):
        """
        Boolean frame, genes by features, True where the table has no value.

        m.sum(axis=1)   features missing per gene
        m.sum(axis=0)   genes missing per feature
        m.all(axis=1)   genes absent from the table entirely
        """
        genes = df[GENE_COL].drop_duplicates()
        return self.table.reindex(genes).isna()