# -*- coding: utf-8 -*-
"""Rebuild the near-300 real dataset from candidates verified in the SG master table.

Candidate labels determine only the class. Every selected addition must match an
actual SG-filtered point by coordinate, and its fid, velocity, coherence, and
time series are copied from the SG master table.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
SOURCE_POOL = DATA_DIR / "real6_expanded_candidate_2400.csv"
OLD_NEAR300 = DATA_DIR / "real6_near300_per_class_1783.csv"
SG_MASTER = DATA_DIR / "SG_Filtered_subsidence_candidates_full_755780.csv"

OUTPUT = DATA_DIR / "real6_near300_per_class_1783_sg_verified.csv"
OUTPUT_DEDUP = DATA_DIR / "real6_near300_per_class_sg_verified_deduplicated.csv"
MANIFEST = DATA_DIR / "real6_near300_per_class_1783_sg_verified_manifest.csv"
REJECTED = DATA_DIR / "real6_near300_per_class_1783_sg_rejected_candidates.csv"
REPORT = DATA_DIR / "real6_near300_per_class_1783_sg_verified_report.json"

TARGET = {0: 300, 1: 300, 2: 300, 3: 300, 4: 300, 5: 283}
CLASS_NAMES = {
    0: "Stable",
    1: "Linear",
    2: "Piecewise",
    3: "Decelerating",
    4: "Accelerating",
    5: "Undefined",
}
SEED = 521
COORD_DECIMALS = 6
CHUNK_SIZE = 50_000


def coordinate_keys(frame: pd.DataFrame) -> pd.MultiIndex:
    return pd.MultiIndex.from_arrays(
        [
            pd.to_numeric(frame["xpos"], errors="coerce").round(COORD_DECIMALS),
            pd.to_numeric(frame["ypos"], errors="coerce").round(COORD_DECIMALS),
        ],
        names=["xpos_key", "ypos_key"],
    )


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def collect_sg_rows(pool: pd.DataFrame, data_columns: list[str]) -> pd.DataFrame:
    wanted_keys = coordinate_keys(pool)
    wanted_unique = wanted_keys.unique()
    matches = []

    for chunk in pd.read_csv(
        SG_MASTER,
        usecols=data_columns,
        chunksize=CHUNK_SIZE,
        low_memory=False,
    ):
        mask = coordinate_keys(chunk).isin(wanted_unique)
        if mask.any():
            matches.append(chunk.loc[mask, data_columns].copy())

    if not matches:
        raise RuntimeError("No coordinates from the candidate pool were found in the SG master table")

    sg_rows = pd.concat(matches, ignore_index=True)
    sg_rows["_coord_key"] = list(coordinate_keys(sg_rows))
    duplicate_keys = sg_rows.loc[
        sg_rows["_coord_key"].duplicated(keep=False), "_coord_key"
    ].unique()
    if len(duplicate_keys):
        raise RuntimeError(
            f"SG master table has {len(duplicate_keys)} ambiguous duplicate coordinates "
            "among candidate locations"
        )
    return sg_rows


def rebuild_dataset(
    pool: pd.DataFrame,
    sg_rows: pd.DataFrame,
    data_columns: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    pool = pool.copy()
    pool["_coord_key"] = list(coordinate_keys(pool))
    sg_by_key = {
        row["_coord_key"]: row
        for _, row in sg_rows.iterrows()
    }

    is_added = pool["fid"].astype(str).str.startswith("ADD_")
    original = pool.loc[~is_added].copy()
    additions = pool.loc[is_added].copy()

    parts = []
    manifest_rows = []
    rejected_rows = []
    used_coordinates = set()

    for label, target in TARGET.items():
        base = original[original["Label"] == label].copy()
        if len(base) > target:
            kept = base.sample(target, random_state=SEED + label).sort_index()
        else:
            kept = base

        parts.append(kept[data_columns + ["Label"]])
        for source_index, row in kept.iterrows():
            key = row["_coord_key"]
            used_coordinates.add(key)
            manifest_rows.append(
                {
                    "Source_Row_Index": int(source_index),
                    "Candidate_fid": row["fid"],
                    "SG_fid": row["fid"],
                    "Label": label,
                    "Class": CLASS_NAMES[label],
                    "Provenance": "Original_1477",
                    "Coordinate_Key": str(key),
                    "SG_Match_Status": "original retained",
                }
            )

        need = target - len(kept)
        selected_count = 0
        for source_index, candidate in additions[additions["Label"] == label].sort_index().iterrows():
            if selected_count >= need:
                break

            key = candidate["_coord_key"]
            rejection_reason = None
            if key not in sg_by_key:
                rejection_reason = "coordinate absent from SG-filtered master table"
            elif key in used_coordinates:
                rejection_reason = "coordinate duplicates an already selected row"

            if rejection_reason:
                rejected_rows.append(
                    {
                        "Source_Row_Index": int(source_index),
                        "Candidate_fid": candidate["fid"],
                        "Label": label,
                        "Class": CLASS_NAMES[label],
                        "xpos": candidate["xpos"],
                        "ypos": candidate["ypos"],
                        "Reason": rejection_reason,
                    }
                )
                continue

            sg_row = sg_by_key[key]
            verified = sg_row[data_columns].copy()
            verified["Label"] = label
            parts.append(pd.DataFrame([verified]))
            used_coordinates.add(key)
            selected_count += 1

            manifest_rows.append(
                {
                    "Source_Row_Index": int(source_index),
                    "Candidate_fid": candidate["fid"],
                    "SG_fid": sg_row["fid"],
                    "Label": label,
                    "Class": CLASS_NAMES[label],
                    "Provenance": "Candidate_label_SG_verified",
                    "Coordinate_Key": str(key),
                    "SG_Match_Status": "exact coordinate match",
                    "Candidate_Vel": candidate["Vel"],
                    "SG_Vel": sg_row["Vel"],
                    "Candidate_coherence": candidate["coherence"],
                    "SG_coherence": sg_row["coherence"],
                }
            )

        if selected_count != need:
            raise RuntimeError(
                f"{CLASS_NAMES[label]} needs {need} additions, but only "
                f"{selected_count} unique SG-verified candidates were selected"
            )

    output = pd.concat(parts, ignore_index=True)
    output = output[data_columns + ["Label"]]
    manifest = pd.DataFrame(manifest_rows)
    rejected = pd.DataFrame(rejected_rows)
    return output, manifest, rejected


def deduplicate_coordinates(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    work = frame.copy()
    group_sizes = work.groupby(["xpos", "ypos"], dropna=False).size()
    duplicate_keys = group_sizes[group_sizes > 1].index

    drop_indices = set()
    conflicting_groups = 0
    same_label_groups = 0
    for key in duplicate_keys:
        group = work[(work["xpos"] == key[0]) & (work["ypos"] == key[1])]
        if group["Label"].nunique() > 1:
            conflicting_groups += 1
            drop_indices.update(group.index.tolist())
            continue

        same_label_groups += 1
        coherence = pd.to_numeric(group["coherence"], errors="coerce").fillna(-np.inf)
        keep_index = coherence.idxmax()
        drop_indices.update(index for index in group.index if index != keep_index)

    cleaned = work.drop(index=sorted(drop_indices)).reset_index(drop=True)
    if cleaned.duplicated(["xpos", "ypos"]).any():
        raise AssertionError("Coordinate deduplication failed")

    stats = {
        "input_rows": int(len(work)),
        "output_rows": int(len(cleaned)),
        "duplicate_coordinate_groups": int(len(duplicate_keys)),
        "same_label_duplicate_groups_kept_one": int(same_label_groups),
        "conflicting_label_groups_removed_entirely": int(conflicting_groups),
        "rows_removed": int(len(work) - len(cleaned)),
    }
    return cleaned, stats


def main() -> None:
    pool = pd.read_csv(SOURCE_POOL, low_memory=False)
    old_near300 = pd.read_csv(OLD_NEAR300, low_memory=False)
    date_columns = [column for column in pool.columns if str(column).startswith("D")]
    data_columns = ["fid", "xpos", "ypos", "Vel", "coherence"] + date_columns

    sg_header = pd.read_csv(SG_MASTER, nrows=0).columns
    missing_sg_columns = [column for column in data_columns if column not in sg_header]
    if missing_sg_columns:
        raise ValueError(f"SG master table is missing columns: {missing_sg_columns}")

    sg_rows = collect_sg_rows(pool, data_columns)
    output, manifest, rejected = rebuild_dataset(pool, sg_rows, data_columns)

    counts = output["Label"].value_counts().reindex(range(6), fill_value=0).to_dict()
    if counts != TARGET:
        raise AssertionError(f"Unexpected class counts: {counts}")
    if output[["fid", "xpos", "ypos", "Vel", "coherence"]].isna().any().any():
        raise ValueError("SG-verified output still contains missing core metadata")
    if not np.isfinite(output[date_columns].to_numpy(dtype=float)).all():
        raise ValueError("SG-verified output contains non-finite time-series values")

    cleaned, deduplication = deduplicate_coordinates(output)

    old_additions = old_near300[old_near300["fid"].astype(str).str.startswith("ADD_")]
    new_additions = manifest[manifest["Provenance"] == "Candidate_label_SG_verified"]
    old_keys = set(coordinate_keys(old_additions))
    new_keys = {
        tuple(map(float, key.strip("()").split(",")))
        for key in new_additions["Coordinate_Key"]
    }

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(OUTPUT, index=False, encoding="utf-8-sig")
    cleaned.to_csv(OUTPUT_DEDUP, index=False, encoding="utf-8-sig")
    manifest.to_csv(MANIFEST, index=False, encoding="utf-8-sig")
    rejected.to_csv(REJECTED, index=False, encoding="utf-8-sig")

    report = {
        "source_candidate_pool": str(SOURCE_POOL),
        "sg_master": str(SG_MASTER),
        "output": str(OUTPUT),
        "deduplicated_output": str(OUTPUT_DEDUP),
        "selection_seed": SEED,
        "coordinate_match_decimals": COORD_DECIMALS,
        "rows": int(len(output)),
        "class_counts": {CLASS_NAMES[label]: int(counts[label]) for label in range(6)},
        "original_rows_retained": int(
            (manifest["Provenance"] == "Original_1477").sum()
        ),
        "sg_verified_additions": int(
            (manifest["Provenance"] == "Candidate_label_SG_verified").sum()
        ),
        "selected_additions_missing_core_metadata": int(
            output.loc[
                output["fid"].isin(new_additions["SG_fid"]),
                ["Vel", "coherence"],
            ].isna().any(axis=1).sum()
        ),
        "old_additions_not_retained": int(len(old_keys - new_keys)),
        "replacement_additions": int(len(new_keys - old_keys)),
        "rejected_candidate_reasons": (
            rejected["Reason"].value_counts().to_dict() if len(rejected) else {}
        ),
        "coordinate_duplicates_before_cleanup": int(
            output.duplicated(["xpos", "ypos"], keep=False).sum()
        ),
        "deduplication": deduplication,
        "deduplicated_class_counts": {
            CLASS_NAMES[label]: int(value)
            for label, value in cleaned["Label"]
            .value_counts()
            .reindex(range(6), fill_value=0)
            .to_dict()
            .items()
        },
        "output_sha256": file_sha256(OUTPUT),
        "deduplicated_output_sha256": file_sha256(OUTPUT_DEDUP),
        "important": (
            "Candidate labels supply only the class. All selected additions copy "
            "fid, coordinates, velocity, coherence, and SG time series from an "
            "exact coordinate match in the 755,780-row SG-filtered master table."
        ),
    }
    REPORT.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
