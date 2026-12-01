"""
Pick the DataSAIL run whose split sizes land closest to the requested fractions,
and copy its split table out.

    python -m scripts.split_genes.choose_datasail_run data/split/datasail_results_12734270.tar.gz
    python -m scripts.split_genes.choose_datasail_run <tarball or dir> --split-spec 0.70:0.15:0.15

Ranks on the AFTER-MOVE sizes, not the sizes DataSAIL built. The file that gets
used downstream is <run>/*_splits_move_to_train.tsv, which has the leaking genes
reassigned to train, so its proportions are the ones that matter.

Two numbers per run:
    max_dev    the largest deviation from a requested fraction, over the splits.
               This is the one to rank on, since a run can look fine on average
               while one split is badly off.
    total_dev  the deviations summed, as a tiebreak.

A run is only eligible if the leakage check came back clean, meaning no gene has
a cross-set relative after the move.

The winning run's split table is copied to --out-dir as chosen_split.tsv, with
chosen_run.txt recording which run it came from.
"""

import argparse
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path

import pandas as pd

OUT_DIR = "data/split/prepped"
DEFAULT_SPEC = "0.70:0.15:0.15"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results",
                   help="datasail_results_*.tar.gz, or the extracted "
                        "datasail_<tech>_<sim>_<cluster>.<proc> directory")
    p.add_argument("--split-spec", default=DEFAULT_SPEC,
                   help=f"colon-separated target fractions for train:val:test, "
                        f"default {DEFAULT_SPEC}")
    p.add_argument("--out-dir", default=OUT_DIR)
    p.add_argument("--top", type=int, default=5, help="runs to show in detail")
    return p.parse_args()


def results_dir(path, tmp):
    """
    The directory holding split_sizes.tsv, extracting the tarball if given one.
    """
    path = Path(path)
    if path.is_dir():
        return path

    # extractall gained the filter argument in 3.12 and errors on it before that
    kwargs = {"filter": "data"} if sys.version_info >= (3, 12) else {}
    with tarfile.open(path) as tar:
        tar.extractall(tmp, **kwargs)

    found = sorted(Path(tmp).glob("**/datasail_*/split_sizes.tsv"))
    assert len(found) == 1, \
        f"expected one results directory in {path.name}, found {len(found)}"
    return found[0].parent


def main():
    args = parse_args()
    fracs = [float(f) for f in args.split_spec.split(":")]
    names = ["train", "val", "test"][:len(fracs)]
    target = dict(zip(names, fracs))
    assert abs(sum(fracs) - 1) < 1e-9, f"{args.split_spec} does not sum to 1"

    with tempfile.TemporaryDirectory() as tmp:
        d = results_dir(args.results, tmp)

        sizes = pd.read_csv(d / "split_sizes.tsv", sep="\t")
        after = pd.read_csv(d / "leakage_after_move.tsv", sep="\t")

        # Deviation from the fractions asked for here, not the ones the job ran
        # with, so a split can be re-targeted without re-running DataSAIL.
        sizes["target_frac"] = sizes.split.map(target)
        assert sizes.target_frac.notna().all(), \
            f"--split-spec names {names} but the run has {sorted(sizes.split.unique())}"
        sizes["dev"] = (sizes.pct_after_move / 100 - sizes.target_frac).abs()

        ranked = (sizes.groupby("run")
                  .agg(max_dev=("dev", "max"),
                       total_dev=("dev", "sum"),
                       n_moved=("n_moved_in", "max"),
                       n_total=("n_total", "first"))
                  .reset_index())

        # A run is eligible only if nothing leaks after the move.
        leftover = (after[after.kind == "after_move"]
                    .groupby("run").n_with_relative.sum()
                    .rename("leak_after_move"))
        ranked = ranked.join(leftover, on="run")
        ranked["clean"] = ranked.leak_after_move == 0
        ranked = ranked.sort_values(["clean", "max_dev", "total_dev"],
                                    ascending=[False, True, True])

        print(f"{len(ranked)} runs in {d.name}, ranked against "
              f"{args.split_spec}\n")
        print(ranked.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

        best = ranked.iloc[0]
        assert best.clean, "no run is leakage-free after the move"

        # Per-split detail for the best few. "as built" is what DataSAIL
        # produced and "after move" is what the file on disk holds, which is
        # what gets used. They differ because the leakage move adds genes to
        # train, so a run can move toward or away from the target.
        sizes["off_by_pp"] = sizes.pct_after_move - sizes.target_frac * 100
        for run in ranked.head(args.top).run:
            r = sizes[sizes.run == run].set_index("split").loc[names]
            print(f"\n--- {run}   worst {r.off_by_pp.abs().max():.2f}pp   "
                  f"{int(r.n_moved_in.max())} genes moved to train")
            print(f"{'split':6s} {'target':>7s} {'as built':>9s} "
                  f"{'after move':>11s} {'n':>6s} {'off by':>9s}")
            for split_name, row in r.iterrows():
                print(f"{split_name:6s} {row.target_frac * 100:6.1f}% "
                      f"{row.pct_actual:8.2f}% {row.pct_after_move:10.2f}% "
                      f"{int(row.n_after_move):6d} {row.off_by_pp:+7.2f}pp")

        # Copy the winner out before the temp directory goes away.
        split_file = next((d / best.run).glob("*_splits_move_to_train.tsv"))
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy(split_file, out_dir / "chosen_split.tsv")
        (out_dir / "chosen_run.txt").write_text(
            f"{d.name}/{best.run}/{split_file.name}\n"
            f"target {args.split_spec}\n"
            f"max_dev {best.max_dev:.4f}\n"
            f"genes moved to train {int(best.n_moved)}\n"
            f"genes total {int(best.n_total)}\n")

    print(f"\nchosen run {best.run}  max_dev {best.max_dev:.4f}  "
          f"{int(best.n_moved)} genes moved to train")
    print(f"wrote {out_dir}/chosen_split.tsv")
    print(f"wrote {out_dir}/chosen_run.txt")


if __name__ == "__main__":
    main()