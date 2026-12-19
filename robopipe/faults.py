"""Fault injection: realistic data bugs applied to one clean episode DataFrame."""
import numpy as np

from .dataset import A, Q, QUAT

FAULTS = ["nan_values", "frame_drop", "fps_mismatch", "duplicate_timestamps", "degree_units", "quat_order", "joint_spike"]


def inject(df, fault, rng):
    df = df.copy()
    n = len(df)
    if fault == "nan_values":
        rows = rng.choice(n, size=rng.integers(1, 4), replace=False)
        df.loc[df.index[rows], Q[int(rng.integers(0, 5))]] = np.nan
    elif fault == "frame_drop":  # rows lost, original indices/timestamps kept
        k = int(rng.integers(3, 9))
        start = int(rng.integers(5, n - k - 5))
        df = df.drop(df.index[start : start + k])
    elif fault == "fps_mismatch":  # logged at 30 Hz while metadata says 20 Hz
        df["timestamp"] = df["timestamp"] * (20 / 30)
    elif fault == "duplicate_timestamps":
        rows = rng.choice(np.arange(1, n), size=int(rng.integers(1, 4)), replace=False)
        for r in rows:
            df.iloc[r, df.columns.get_loc("timestamp")] = df.iloc[r - 1, df.columns.get_loc("timestamp")]
    elif fault == "degree_units":  # joint angles + actions written in degrees
        df[Q + A] = np.degrees(df[Q + A].to_numpy())
    elif fault == "quat_order":  # w,x,y,z written as x,y,z,w under the same column names
        df[QUAT] = df[QUAT].to_numpy()[:, [1, 2, 3, 0]]
    elif fault == "joint_spike":  # single-frame encoder glitch on one joint
        r = int(rng.integers(5, n - 5))
        c = Q[int(rng.integers(0, 5))]
        df.iloc[r, df.columns.get_loc(c)] += rng.choice([-1, 1]) * rng.uniform(0.5, 1.5)
    else:
        raise ValueError(fault)
    return df
