"""LeRobot-style dataset on disk: one parquet of frames + meta/info.json (not LeRobotDataset-compatible)."""
import hashlib
import json
import pathlib

import numpy as np
import pandas as pd

from .sim import ARM_JOINTS, CONTROL_HZ

Q = [f"q{i}" for i in range(5)]
A = [f"a{i}" for i in range(5)]
POS = ["ee_x", "ee_y", "ee_z"]
QUAT = ["quat_w", "quat_x", "quat_y", "quat_z"]
TGT = ["tgt_x", "tgt_y", "tgt_z"]


def episodes_to_frame(episodes):
    dfs = []
    for idx, ep in enumerate(episodes):
        n = len(ep["q"])
        df = pd.DataFrame(ep["q"], columns=Q)
        df[A] = ep["action"]
        df[POS] = ep["ee_pos"]
        df[QUAT] = ep["ee_quat"]
        df[TGT] = ep["target"]
        df.insert(0, "frame_index", np.arange(n))
        df.insert(0, "timestamp", np.arange(n) / CONTROL_HZ)
        df.insert(0, "episode_index", idx)
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True)


def info():
    return dict(
        embodiment="so_arm100",
        fps=CONTROL_HZ,
        joint_names=ARM_JOINTS,
        units=dict(joints="rad", position="m", time="s"),
        quaternion_order="wxyz",
        frame="world",
    )


def save(df, root):
    root = pathlib.Path(root)
    (root / "meta").mkdir(parents=True, exist_ok=True)
    df.to_parquet(root / "frames.parquet", index=False)
    (root / "meta" / "info.json").write_text(json.dumps(info(), indent=2))


def load(root):
    root = pathlib.Path(root)
    return pd.read_parquet(root / "frames.parquet"), json.loads((root / "meta" / "info.json").read_text())


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
