"""Automated validation of robot episodes against an embodiment registry + FK consistency."""
import numpy as np

from .dataset import POS, Q, QUAT, A
from .fk import mat_to_quat_wxyz, quat_to_mat

# Thresholds are set from physical/registry quantities, not tuned on the fault benchmark.
POS_TOL = 0.01          # m, recorded EE vs FK(q)
RANGE_TOL = 0.1         # rad outside joint limits
RANGE_FRAC = 0.10       # fraction of frames outside limits to flag units
FPS_TOL = 0.05          # relative error in median dt
QUAT_ROT_TOL = 0.05     # Frobenius norm of rotation-matrix difference


def make_registry(env, info, max_step):
    return dict(
        fps=info["fps"],
        q_lo=env.q_lo,
        q_hi=env.q_hi,
        max_joint_step=max_step,  # rad per frame
        fk=env.fk,
        quat_order=info["quaternion_order"],
    )


def _rot_err(R_a, R_b):
    return np.linalg.norm(R_a - R_b, axis=(1, 2))


def validate_episode(df, reg):
    """Return a sorted list of issue codes found in one episode."""
    issues = set()
    num = df[["timestamp"] + Q + A + POS + QUAT].to_numpy(dtype=float)
    if not np.isfinite(num).all():
        issues.add("NAN_VALUES")
        return sorted(issues)  # later checks need finite numbers

    ts = df["timestamp"].to_numpy()
    dt = np.diff(ts)
    fps = reg["fps"]
    if (dt <= 0).any():
        issues.add("TIMESTAMP_NOT_INCREASING")
    elif (dt > 1.5 / fps).any():
        issues.add("TIMESTAMP_GAP")
    if len(dt) and abs(np.median(dt) * fps - 1) > FPS_TOL and not (dt <= 0).any():
        issues.add("SAMPLING_RATE_MISMATCH")
    fi = df["frame_index"].to_numpy()
    if (np.diff(fi) != 1).any():
        issues.add("FRAME_INDEX_GAP")

    q = df[Q].to_numpy()
    out = (q < reg["q_lo"] - RANGE_TOL) | (q > reg["q_hi"] + RANGE_TOL)
    units_bad = out.any(axis=1).mean() > RANGE_FRAC
    if units_bad:
        issues.add("JOINT_UNITS_SUSPECT")

    if not units_bad:
        step = np.abs(np.diff(q, axis=0)).max()
        if step > reg["max_joint_step"]:
            issues.add("JOINT_JUMP")
        pos_fk, R_fk = reg["fk"].fk(q)
        pos_err = np.linalg.norm(pos_fk - df[POS].to_numpy(), axis=1)
        if np.median(pos_err) > POS_TOL:
            issues.add("EE_POSE_MISMATCH")
        quat = df[QUAT].to_numpy()
        nrm = np.linalg.norm(quat, axis=1)
        if np.abs(nrm - 1).max() > 1e-3:
            issues.add("QUAT_NOT_UNIT")
        else:
            as_declared = _rot_err(quat_to_mat(quat), R_fk).mean()
            reinterpreted = _rot_err(quat_to_mat(quat[:, [3, 0, 1, 2]]), R_fk).mean()
            if as_declared > QUAT_ROT_TOL:
                issues.add("QUAT_ORDER_SWAPPED" if reinterpreted < QUAT_ROT_TOL else "QUAT_MISMATCH")
    return sorted(issues)


def validate_dataset(df, reg):
    return {int(ep): validate_episode(g, reg) for ep, g in df.groupby("episode_index")}
