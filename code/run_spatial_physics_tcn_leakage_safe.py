"""Leakage-safe entry point that keeps identical coordinates in one split."""

import numpy as np
import pandas as pd

import run_spatial_physics_tcn_patent_prototype as prototype


_loaded_data = None
_original_load_real_data = prototype.load_real_data


def load_real_data(path):
    global _loaded_data
    _loaded_data = _original_load_real_data(path)
    return _loaded_data


def coordinate_groups(data):
    longitude = pd.to_numeric(data.frame["xpos"], errors="raise").round(8).astype(str)
    latitude = pd.to_numeric(data.frame["ypos"], errors="raise").round(8).astype(str)
    return (longitude + "_" + latitude).to_numpy()


def split_random_duplicate_safe(labels):
    if _loaded_data is None:
        raise RuntimeError("必须先加载数据再进行坐标组安全划分。")
    indices = np.arange(len(labels))
    groups = coordinate_groups(_loaded_data)
    development, test = prototype.best_group_split(
        indices,
        labels,
        groups,
        test_size=0.30,
        seed=prototype.FIXED_SPLIT_SEED,
    )
    train, validation = prototype.best_group_split(
        development,
        labels,
        groups,
        test_size=0.15,
        seed=prototype.FIXED_SPLIT_SEED + 10000,
    )
    return train, validation, test


def split_spatial_blocks(data, block_size_m):
    xy = data.coordinates_m
    gx = np.floor((xy[:, 0] - xy[:, 0].min()) / block_size_m).astype(np.int64)
    gy = np.floor((xy[:, 1] - xy[:, 1].min()) / block_size_m).astype(np.int64)
    groups = np.char.add(np.char.add(gx.astype(str), "_"), gy.astype(str))
    indices = np.arange(len(data.labels))
    development, test = prototype.best_group_split(
        indices,
        data.labels,
        groups,
        test_size=0.30,
        seed=prototype.FIXED_SPLIT_SEED,
    )
    train, validation = prototype.best_group_split(
        development,
        data.labels,
        groups,
        test_size=0.15,
        seed=prototype.FIXED_SPLIT_SEED + 10000,
    )
    return train, validation, test, groups


prototype.load_real_data = load_real_data
prototype.split_random = split_random_duplicate_safe
prototype.split_spatial_blocks = split_spatial_blocks


if __name__ == "__main__":
    prototype.main()
