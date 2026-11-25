import numpy as np
import pandas as pd

FEATURES = "data/genes/features/rna-seq-EdgeR_Normalized_Data.tsv"
TABLE_GENE_COL = "Gene"
GENE_COL = "UID"
STRAIN_COL = "strain"
VALUE_COL = "logFC"


def load_table(path=FEATURES):
    """
    Long frame with three columns: UID, strain, logFC, one row per
    gene-strain pair.

    The file is wide: a <strain>_logFC and a <strain>_FDR column per strain.
    Keep the logFC columns, strip the suffix so the names are strain names,
    then melt the strains down into a column of their own.
    """
    table = pd.read_csv(path, sep="\t").set_index(TABLE_GENE_COL)
    assert table.index.is_unique, "RNA-seq table has duplicate gene rows"

    # keep only the logFC columns, and name them by strain
    table = table.filter(like="_logFC")
    table.columns = table.columns.str.removesuffix("_logFC")

    # one row per gene-strain pair
    table = table.melt(var_name=STRAIN_COL, value_name=VALUE_COL, ignore_index=False)
    return table.rename_axis(GENE_COL).reset_index()


class RnaSeqFeatures:
    """
    Native expression of a gene in a strain

    add_indicator  append a missing__rnaseq flag, 1 for genes with no row
    fill           what a missing cell becomes. None leaves NaN
                   for models that handle it.
    standardize    (x - train mean) / train sd
    """

    def __init__(self, add_indicator=True, fill="median", standardize=False):
        assert fill in (None, "zero", "median", "mean"), f"unknown fill: {fill}"
        self.table = load_table()
        self.add_indicator = add_indicator
        self.fill = fill
        self.standardize = standardize

    def _rows(self, df):
        """
        Table rows for df, one per row of df, in order.

        A left merge keeps every row of df and in its order, and a gene-strain
        pair with no row in the table comes back as NaN.
        """
        merged = df[[GENE_COL, STRAIN_COL]].merge(self.table, how="left", on=[GENE_COL, STRAIN_COL])
        return merged[[VALUE_COL]]

    def fit(self, train):
        """
        Record the columns and the train statistics they need.
        """
        rows = self._rows(train)
        self.keep = list(rows.columns)

        if self.fill is None:
            self.fill_stat = None
            base = rows
        elif self.fill == "zero":
            self.fill_stat = pd.Series(0.0, index=self.keep)
            base = rows.fillna(0.0)
        else:
            self.fill_stat = getattr(rows, self.fill)(axis=0)
            assert self.fill_stat.notna().all(), "no train values for some column"
            base = rows.fillna(self.fill_stat)

        self.mean = base.mean(axis=0)
        self.std = base.std(axis=0, ddof=0).replace(0.0, 1.0)
        return self

    def transform(self, df):
        """
        One row per row of df, in order, indexed by gene.
        """
        rows = self._rows(df)

        out = rows
        if self.fill is not None:
            out = out.fillna(self.fill_stat)
        if self.standardize:
            out = (out - self.mean) / self.std
        out = out.astype(np.float32)

        if self.add_indicator:
            out["missing__rnaseq"] = rows[VALUE_COL].isna().to_numpy(np.float32)

        out.index = df[GENE_COL].to_numpy()
        return out

    def feature_names(self):
        return self.keep + (["missing__rnaseq"] if self.add_indicator else [])

    def missing_genes(self, df):
        """
        Genes in df with no row in the RNA-seq table.
        """
        genes = df[GENE_COL].drop_duplicates()
        return genes[~genes.isin(self.table[GENE_COL])].to_numpy()

    