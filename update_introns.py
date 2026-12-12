#!/usr/bin/env python3
"""
update_introns.py
=================

Update intron start / end coordinates (column 3)
using positions predicted by SpliSync.

Input files
-----------
1. intron_file (as written by bed12_to_introns.py: the junctions of each read
   in order, intron start before intron end)
   id  chrom  coord  is_end  strand
   1   chr1   14829  0       -
   …

2. pred_file
   chrom  coord  score  is_end  strand
   chr1   14830  0.96   0      -
   …
   Intron starts are reported at coord + 1, intron ends at coord.

3. bed_file: the BED12 file the intron file was made from (read start and end).

Rules
-----
* Each junction end moves to the nearest predicted site with
  |distance| < threshold. An end already on a predicted site stays;
  ties go to the higher score.
* Every exon and intron of a read keeps at least 1 bp. If an internal exon
  collapses, its two ends move to the closest pair of predicted sites that
  keeps it; otherwise the offending ends return to their aligned positions.
  No read or exon is removed.

CLI
---
$ ./update_introns.py introns.tsv preds.tsv --bed reads.bed12 -o introns.updated.tsv
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd


# IO helpers
def read_introns(path: Path) -> pd.DataFrame:
    """
    Load intron file (5 columns, no header).

    Returns a DataFrame with named columns for clarity.
    """
    cols = ["id", "chrom", "coord", "is_end", "strand"]
    df = pd.read_csv(path, sep="\t", header=None, names=cols, dtype={"coord": int})
    df["is_end"] = df["is_end"].astype(bool)
    return df


def read_predictions(path: Path) -> pd.DataFrame:
    """
    Load chrom, coord and score of the predicted sites, sorted by position.

    A position listed twice keeps its highest score; a file with only chrom and
    coord gets a score of 0.
    """
    df = pd.read_csv(path, sep="\t", header=None)
    preds = pd.DataFrame(
        {
            "chrom": df[0].astype(str),
            "coord": df[1].astype(np.int64),
            "score": df[2].astype(float) if df.shape[1] > 2 else 0.0,
        }
    )
    return (
        preds.sort_values(["chrom", "coord", "score"])
        .drop_duplicates(["chrom", "coord"], keep="last")
        .reset_index(drop=True)
    )


def read_bed_bounds(path: Path) -> pd.DataFrame:
    """Load chromStart and chromEnd of each BED12 row, indexed as in bed12_to_introns.py."""
    bounds = pd.read_csv(path, sep="\t", header=None, comment="#", usecols=[1, 2])
    bounds.columns = ["start", "end"]
    return bounds


def write_introns(df: pd.DataFrame, path: Path) -> None:
    """Write DataFrame without header / index."""
    df.to_csv(path, sep="\t", header=False, index=False)


# Core algorithm
def _check_read_order(ids: np.ndarray, is_start: np.ndarray) -> None:
    """Require each read's rows to be contiguous and to alternate intron start, intron end."""
    new_read = np.r_[True, ids[1:] != ids[:-1]]
    if new_read.sum() != len(np.unique(ids)):
        raise ValueError(
            "rows of a read are not contiguous; use the intron file written by "
            "bed12_to_introns.py"
        )
    rank = np.arange(len(ids)) - np.maximum.accumulate(
        np.where(new_read, np.arange(len(ids)), 0)
    )
    last_row = np.r_[ids[1:] != ids[:-1], True]
    if np.any((rank % 2 == 0) != is_start.astype(bool)) or np.any(is_start[last_row] == 1):
        raise ValueError(
            "junction ends of a read must alternate intron start, intron end; use "
            "the intron file written by bed12_to_introns.py"
        )


def _nearest_sites(
    x: np.ndarray, coords: np.ndarray, scores: np.ndarray, threshold: int
) -> np.ndarray:
    """Nearest predicted site to each position if |distance| < threshold, else the position."""
    k = np.searchsorted(coords, x)
    left = np.clip(k - 1, 0, len(coords) - 1)
    right = np.clip(k, 0, len(coords) - 1)
    far = np.iinfo(np.int64).max
    d_left = np.where(k > 0, x - coords[left], far)
    d_right = np.where(k < len(coords), coords[right] - x, far)
    take_right = (d_right < d_left) | ((d_right == d_left) & (scores[right] > scores[left]))
    dist = np.where(take_right, d_right, d_left)
    target = np.where(take_right, coords[right], coords[left])
    return np.where(dist < threshold, target, x)


def _short_exon_pair(
    x_end: int, x_start: int, coords: np.ndarray, threshold: int
) -> Optional[Tuple[int, int]]:
    """
    Closest pair of predicted sites for the two boundaries of an exon (the intron
    end before it at x_end, the intron start after it at x_start, both in the
    prediction-file frame) that leaves the exon at least 1 bp long.
    """

    def window(x: int) -> np.ndarray:
        lo = np.searchsorted(coords, x - threshold + 1, "left")
        hi = np.searchsorted(coords, x + threshold - 1, "right")
        return coords[lo:hi]

    best = None
    for a in window(x_end):
        for b in window(x_start):
            if b - a >= 2:
                cost = abs(int(a) - x_end) + abs(int(b) - x_start)
                if best is None or cost < best[0]:
                    best = (cost, int(a), int(b))
    return None if best is None else (best[1], best[2])


def update_introns(
    introns: pd.DataFrame,
    preds: pd.DataFrame,
    threshold: int,
    bounds: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    Move each junction end to its nearest predicted site, then make sure every
    exon and intron keeps at least 1 bp. Rows keep their input order.
    Without `bounds` (read start and end), the first and last exons are not checked.
    """
    ids = introns["id"].to_numpy()
    chrom = introns["chrom"].astype(str).to_numpy()
    raw = introns["coord"].to_numpy(dtype=np.int64)
    is_start = (~introns["is_end"].to_numpy(dtype=bool)).astype(np.int64)
    stats = {"junction_ends": len(raw), "moved": 0, "exons_kept_by_pairing": 0, "restored": 0}
    if len(raw) == 0:
        return introns.drop(columns="is_end"), stats
    _check_read_order(ids, is_start)

    sites = {
        c: (g["coord"].to_numpy(np.int64), g["score"].to_numpy(float))
        for c, g in preds.groupby("chrom")
    }
    snapped = raw.copy()
    for c, rows in pd.Series(chrom).groupby(chrom, sort=False).indices.items():
        if c in sites:
            coords, scores = sites[c]
            x = raw[rows] + is_start[rows]
            snapped[rows] = _nearest_sites(x, coords, scores, threshold) - is_start[rows]

    if bounds is not None:
        read_start = bounds["start"].to_numpy(np.int64)[ids]
        read_end = bounds["end"].to_numpy(np.int64)[ids]
    else:
        read_start = np.full(len(raw), np.iinfo(np.int64).min // 2)
        read_end = np.full(len(raw), np.iinfo(np.int64).max // 2)

    new = snapped.copy()
    first = np.r_[True, ids[1:] != ids[:-1]]
    last = np.r_[ids[1:] != ids[:-1], True]
    settled = np.zeros(len(new), dtype=bool)
    while True:
        prev = np.empty_like(new)
        prev[1:] = new[:-1]
        prev[first] = read_start[first]
        bad = np.flatnonzero(new - prev < 1)
        bad_last = np.flatnonzero(last & (read_end - new < 1))
        if bad.size == 0 and bad_last.size == 0:
            break
        before = new.copy()
        for i in bad:
            if first[i]:
                new[i], settled[i] = raw[i], True
                continue
            if is_start[i] and not (settled[i] or settled[i - 1]) and chrom[i] in sites:
                pair = _short_exon_pair(
                    int(raw[i - 1]), int(raw[i]) + 1, sites[chrom[i]][0], threshold
                )
                if pair is not None:
                    new[i - 1], new[i] = pair[0], pair[1] - 1
                    settled[i - 1] = settled[i] = True
                    stats["exons_kept_by_pairing"] += 1
                    continue
            new[i - 1], new[i] = raw[i - 1], raw[i]
            settled[i - 1] = settled[i] = True
        for i in bad_last:
            new[i], settled[i] = raw[i], True
        if np.array_equal(before, new):
            # What is left is already invalid in the input alignment.
            break

    stats["moved"] = int((new != raw).sum())
    stats["restored"] = int(((snapped != raw) & (new == raw)).sum())
    out = introns.drop(columns="is_end").copy()
    out["coord"] = new
    return out, stats


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Snap intron coords to predictions.")
    p.add_argument("introns", type=Path, help="Input intron file (BED-like, 5 cols)")
    p.add_argument("preds", type=Path, help="Prediction file (≥2 cols: chrom, coord)")
    p.add_argument(
        "--bed",
        type=Path,
        required=True,
        help="BED12 file the intron file was made from (read start and end)",
    )
    p.add_argument(
        "-t",
        "--threshold",
        type=int,
        default=21,
        help="Snap only if |distance| < THRESHOLD bp [default: 21, i.e. up to 20 bp]",
    )
    p.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Output file path (default: <introns>.updated_<preds>.threshold<N>.tsv)",
    )
    p.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Increase verbosity (INFO level logging)",
    )
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s: %(message)s",
    )

    logging.info("Reading input files …")
    intron_df = read_introns(args.introns)
    pred_df = read_predictions(args.preds)
    bounds = read_bed_bounds(args.bed)

    logging.info("Updating coordinates …")
    updated, stats = update_introns(intron_df, pred_df, args.threshold, bounds)
    print(
        f"Moved {stats['moved']:,} of {stats['junction_ends']:,} junction ends; "
        f"kept {stats['exons_kept_by_pairing']:,} short exons by pairing; "
        f"restored {stats['restored']:,} ends to their aligned position",
        file=sys.stderr,
    )

    # Determine output path if not provided
    if args.output is None:
        pred_base = args.preds.name
        args.output = args.introns.with_name(
            f"{args.introns.name}.updated_{pred_base}.threshold{args.threshold}"
        )

    logging.info("Writing output → %s", args.output)
    write_introns(updated, args.output)


if __name__ == "__main__":
    main()
