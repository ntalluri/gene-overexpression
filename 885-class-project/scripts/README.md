# Scripts

Predicting overexpression (OE) fitness from gene features, one model per strain.
All commands run from the repo root as modules, so `python -m scripts.<folder>.<script>`.

```
scripts/
  prep_data/     raw data -> cleaned fitness table and gene lists
  split_genes/   gene-level train/val/test splits
  features/      feature blocks, each with fit(train) / transform(df)
  models/        one model per strain, saved as a joblib bundle
  evaluation/    predictions, metrics and weights from a saved bundle
```

## Pipeline order

### 1. Prep

```bash
python -m scripts.prep_data.prep_data
```

Reads `data/oe/Fitness_Scores_Imputed.tsv` and `data/genes/SGD_features.tab`.

- Keeps only the `_Avg_log2_Fitness_Score` columns, 15 strains, and writes
  `data/oe/prepped/fitness_scores.csv`
- Drops dubious ORFs, pseudogenes and blocked reading frames using SGD feature types
- Drops ORFs appearing more than once as `-1`/`-2` suffixed clones. Clone pairs
  correlate between -0.07 and 0.36 while random gene pairs have a median of 0.30,
  so the repeats agree no better than unrelated genes and there is no basis for
  picking one or averaging them
- Drops gene-strain pairs with no fitness score
- Writes the long table `data/oe/prepped/long_fitness_scores.csv` plus the
  dropped-gene records: `dropped_dubious_yorf_ids.csv`,
  `dropped_nan_pairs.csv`, `summary_of_dropped_genes.csv`,
  `NA_genes_by_strain.tsv` (1 = that gene-strain pair was dropped for a NaN score),
  and `yorf_ids_filtered.csv`

**Manual step:** take `yorf_ids_filtered.csv` to UniProt, map Gene_Names to
UniProtKB/Swiss-Prot and set species to `Saccharomyces cerevisiae (strain ATCC 204508 / S288c) (Baker's yeast)`, and download both the FASTA and the TSV. The TSV needs the
columns `From, Entry, Entry Name, Gene Names, Organism, Length, Sequence`.
- You will need to save these files to data/genes/ and rename to whatever you want

```bash
python -m scripts.prep_data.get_yorf_to_accession_mapping
```

Builds the ORF-to-UniProt-accession mapping, which is what bridges the fitness
table (keyed by ORF) to the DataSAIL split (keyed by accession).

**If updated TSV:** You will need to update what file is being used in the code to your new files in the prep_mapping section line 54.

### Why the mapping is not one-to-one

The fitness table is keyed by ORF and the DataSAIL split by UniProt accession, so
the mapping is what joins them. Two cases break the one-to-one assumption, and
both would silently corrupt the split if ignored.

**One protein, two genes.** Three ORF pairs encode identical proteins, so UniProt
returns a single entry for each pair. Only one ORF of each pair appears under
`From`; the other appears only under `Gene Names` and would be dropped by the merge.

| protein | ORFs |
|---|---|
| P02309 | YNL030W, YBR009C |
| P10081 | YKR059W, YJL138C |
| P61830 | YNL031C, YBR010W |

`split_data_by_gene_smart.py` adds the missing ORF back as its own row in
`PROTEIN_GROUPS`, which ties both genes to the same entry and therefore to the
same split. That is required, not cosmetic: two genes with identical protein
sequence must not land on opposite sides of a sequence-similarity split.

**One gene, two entries.** Some ORFs return two UniProt entries, so the merge
duplicates the fitness rows.

| ORF | entries |
|---|---|
| YNL067W-B | P0C5Q8, Q3E767 |

`ONE_GENE_TWO_ENTRIES` forces both entries into the same split, then drops the
duplicate copy.

Net effect on the gene count: three genes added, 1 removed.

Both cases are asserted in `get_yorf_to_accession_mapping.py` via
`expected_missing` and `expected_duplicates`, so a re-download of the UniProt
mapping that changes either set fails loudly instead of quietly shifting genes
between splits.

```bash
bash scripts/prep_data/clean_fasta.bash
```
**If updated FASTA:** You will need to update what file is being used in the code to your new FASTA by setting IN= on line 10
- this will need both the fasta and the mapping from scripts.prep_data.get_yorf_to_accession_mapping

Rewrites the UniProt FASTA headers to bare accessions and checks for duplicate
and missing IDs, so DataSAIL can read it.

### 2. Splits

Run DataSAIL on CHTC first, using `split_genes/run_datasail_split.sh` and
`run_datasail_split.sub` with `clean.fasta`. It runs the technique 15 times with
different random states, so what comes back is 15 candidate splits, not one.

Save the returned `datasail_results_<cluster>.tar.gz` into `data/split/`, then
pick the run whose sizes land closest to the target:

```bash
python -m scripts.split_genes.choose_datasail_run data/split/datasail_results_12734270.tar.gz
python -m scripts.split_genes.choose_datasail_run <tarball> --split-spec 0.75:0.15:0.15
```

`--split-spec` defaults to `0.70:0.15:0.15`. The script reads the tarball
directly, ranks the 15 runs, and writes:

- `data/split/prepped/chosen_split.tsv` — the winning run's split table
- `data/split/prepped/chosen_run.txt` — which run it was, the target, and the
  deviation, so a result can be traced back to a specific split

Two things about how it ranks. It uses the **after-move** sizes, since the file
used downstream is `*_splits_move_to_train.tsv` with the leaking genes already
reassigned to train, and those proportions differ from the ones DataSAIL built.
And it ranks on the **worst** split rather than the average, because a run can
average well while one split is badly off. A run is only eligible if the leakage
check came back clean.

Then build the two split sets:

```bash
python -m scripts.split_genes.split_data_by_gene_random
python -m scripts.split_genes.split_data_by_gene_smart
```

Both write `data/split/prepped/{train,val,test}_{random,smart}.tsv` with columns
`UID, strain, fitness_score, Split`.

Genes are the unit in both, so all 15 strain rows for a gene land in the same set
and no gene leaks between splits.

- **random**: 70/15/15 by gene, seed 15. The easy case.
- **smart**: the DataSAIL C1e run selected above (from choose_datasail_run.py). Genes are clustered by protein sequence similarity (MMseqs2) and whole clusters are assigned to a set, so a held-out gene has no close homolog in train and the model cannot recognize it by its paralog.
### 3. Descriptives

```bash
python -m scripts.prep_data.distribution
python -m scripts.models.variance --split random
```

`distribution.py` writes `figures/all_strains_distribution.png` and
`figures/per_strain_distribution.png`. Scores are roughly normal per strain, some
strains skew negative, and DBVPG1373 is bimodal with the more negative mode coming
from imputed values.

`variance.py` decomposes `y[g,s] = mu + gene[g] + strain[s] + residual[g,s]`:

| component | share |
|---|---|
| gene | 0.374 |
| strain | 0.108 |
| residual | 0.517 |

Over half the variation is specific to a gene-strain combination. Model R^2 is
computed within a strain, where the strain term is constant, so the comparable
reference is 0.374 / (0.374 + 0.517) = **0.420**.

### 4. Models

Each writes `results/models_<model>_<split>_<data>.joblib` holding the fitted
models, the fitted feature blocks, the column order, and the args.

```bash
python -m scripts.models.baselines --split random

python -m scripts.models.ridge  --split random --data categorical
python -m scripts.models.forest --split random --data categorical
python -m scripts.models.pls    --split random --data categorical 
```

`--split {random, smart}`, `--data` takes one or more of `categorical`,
`continuous`, `rnaseq`, `--out-dir` defaults to `results`.

Nothing is selected or predicted at this stage. Every hyperparameter value is fit
and saved, and selection happens in evaluation.

| script | model | grid |
|---|---|---|
| `baselines.py` | OLS on the strain one-hot. Predicts each strain's train mean | none |
| `ridge.py` | Ridge per strain | `alpha`, logspace(1, 6, 25) |
| `forest.py` | RandomForest per strain, 300 trees, `max_features="sqrt"` | `min_samples_leaf` [1, 5, 20] |
| `pls.py` | PLS per strain | `n_components` [1, 2, 3, 5, 8, 12, 20], clipped to the feature count |

### 5. Evaluation

```bash
python -m scripts.evaluation.ridge_evaluate  results/models_ridge_random_categorical.joblib [--test]
python -m scripts.evaluation.forest_evaluate results/models_forest_random_continuous.joblib [--test]
python -m scripts.evaluation.pls_evaluate    results/models_pls_random_categorical.joblib [--test]

python -m scripts.evaluation.feature_importance results/models_ridge_random_categorical.joblib [--top 25]
```

The hyperparameter is always chosen per strain by the lowest val MSE. `--test`
reports test at those same values, so test never influences the choice.

Writes `predictions_<tag>_<split>.tsv.gz` and `metrics_<tag>_<split>.tsv`, with
the selected row flagged. Metrics are `mse`, `rmse` and `r2`, all per strain.
`r2` uses each group's own variance, so negative means worse than predicting that
group's mean.

`feature_importance.py` reads the bundle and the val metrics, takes each strain's
selected model, and reports per-feature importance: `coef_ x train sd` for ridge
and PLS, `feature_importances_` for the forest. Run the matching evaluate script
first.

## Feature blocks

Each class has `fit(train)`, `transform(df)` and `feature_names()`. Statistics
come from train genes only. `transform` returns one row per row of the frame it
is given, so blocks line up with the split frames row for row.

| block | file | contents |
|---|---|---|
| `categorical` | `categorical_features.py` | 1993 0/1 annotation columns (GO terms, RBP targets, regulator targets) |
| `continuous` | `continuous_features.py` | 138 per-gene measurements and sequence properties |
| `rnaseq` | `rna_seq_features.py` | edgeR log2 expression ratio per gene **per strain** |
| one-hot | `one_hot_encoded_features.py` | gene and strain identity, used by the baseline |

Options per block: `add_indicator` appends a `missing__<column>` flag,
`fill` decides what a NaN becomes, `standardize` applies train mean and sd.
Ridge and PLS reject NaN so they use median fill; the forest handles NaN natively
so it uses `fill=None`.

`rnaseq` is the only block whose value depends on the strain as well as the gene,
which is why every block is transformed on the full long frame rather than on
unique genes.

## Scoring notes

- Compare a model's `mse` against the baseline's `mse` for the same strain and
  split. Per-strain baseline `r2` is 0 on train by construction and slightly
  negative on val and test.
- Do not pool MSE across strains. Within-strain variance ranges from 0.31 in
  Y2209 to 4.63 in DBVPG1373, so a pooled number is dominated by a few strains.