"""
Gene annotation features from the curated categorical table. data/genes/features/Features_categorical_Table.csv

One row per gene and ~1993 annotation columns (GO terms, RBP targets,
regulator targets), every cell already a 0/1 indicator. The table has features per gene.
"""

import numpy as np
import pandas as pd
import scipy.sparse as sp

FEATURES = "data/genes/features/Features_categorical_Table.csv"
TABLE_GENE_COL = "gene"
GENE_COL = "UID"


def load_table(path=FEATURES):
    # load the table using pandas
    table = pd.read_csv(path).set_index(TABLE_GENE_COL)
    
    # make sure that gene rows are not duplicated
    assert table.index.is_unique, "annotation table has duplicate gene rows"

    # Check that everything is 0 and 1s
    # An int8 cast would silently truncate a continuous column, so fail here.
    bad = ~table.isin([0, 1]) & table.notna()
    assert not bad.to_numpy().any(), \
        f"table is not all 0/1, e.g. {list(table.columns[bad.any(axis=0)][:5])}"
    return table

class CategoricalFeatures:
    """0/1 annotation features. Nothing is pruned, nothing is scaled."""


    def __init__(self, add_indicator=True, fill_value=0.0):
        """
        table          will load the feature table using load_table()s
        add_indicator  append one 0/1 column per feature with a NaN in train
                       to show what is missing
        fill_value     what a NaN becomes. Pass None to leave NaN in place,
                       for models that handle missing values natively.
        """

        self.table = load_table()
        self.add_indicator = add_indicator
        self.fill_value = fill_value

    
    def fit(self, train):
        """
        Fix the feature columns and the indicator columns.

        train is unused. No pruning happens, and an indicator is added for
        every column rather than only the ones with a NaN among train genes,
        so there is no train statistic to compute. Prune or count here if that
        changes.
        """
        self.keep_cols = list(self.table.columns)
        self.indicators = list(self.table.columns) if self.add_indicator else []
        return self


    def transform(self, df):
        """
        tranform each df (train/val/test)
        
        NaN's becomes 0 at default (If None they are left as NaN's), 
        plus one indicator per column that tells us what values were missing and what wasn't
        """
        # keep the rows for that specific split (train/val/test split)
        rows = self.table.reindex(df[GENE_COL])

        # fill NaNs
        out = rows[self.keep_cols].astype(np.float32)
        if self.fill_value is not None:
            out = out.fillna(self.fill_value)

        # add indicator column to say what values are missing
        if self.indicators:
            ind = pd.DataFrame(
                rows[self.indicators].isna().to_numpy(np.float32),
                index=out.index,
                columns=[f"missing__{c}" for c in self.indicators],
            )
            out = pd.concat([out, ind], axis=1)

        return out

    def space_efficient_transform(self, df):
        """
        Same matrix as transform(), stored as CSR to save space
        """
        return sp.csr_matrix(self.transform(df).to_numpy())

    def feature_names(self):
        """
        Get back the features used
        """
        return list(self.keep_cols)

    def missing_features(self, df):
        """
        Boolean frame, genes by features, True where the table has no value.
        
        Useful summaries:
            m.sum(axis=1)   features missing per gene
            m.sum(axis=0)   genes missing per feature
            m.all(axis=1)   genes absent from the table entirely
        """

        genes = df[GENE_COL].drop_duplicates()
        return self.table.reindex(genes).isna()