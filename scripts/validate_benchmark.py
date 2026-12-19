"""Inject known faults into clean episodes and measure validator recall / false-positive rate."""
import json
from common import ROOT, cfg, write_manifest, np
from robopipe import dataset
from robopipe.faults import FAULTS, inject
from robopipe.sim import ReachEnv
from robopipe.validate import make_registry, validate_episode

EXPECTED = {
    "nan_values": {"NAN_VALUES"},
    "frame_drop": {"TIMESTAMP_GAP", "FRAME_INDEX_GAP"},
    "fps_mismatch": {"SAMPLING_RATE_MISMATCH"},
    "duplicate_timestamps": {"TIMESTAMP_NOT_INCREASING"},
    "degree_units": {"JOINT_UNITS_SUSPECT"},
    "quat_order": {"QUAT_ORDER_SWAPPED"},
    "joint_spike": {"JOINT_JUMP"},
}

c = cfg()
env = ReachEnv()
df, info = dataset.load(ROOT / "data" / "faultbench_clean")
stats = json.loads((ROOT / "data" / "stats.json").read_text())
reg = make_registry(env, info, max_step=2 * stats["max_joint_step_clean"])
eps = {int(k): g.reset_index(drop=True) for k, g in df.groupby("episode_index")}
rng = np.random.default_rng(c["data_seeds"]["corruption"])
ids = np.array(sorted(eps))
n = c["faultbench_episodes_per_fault"]

rows = []
clean_ids = rng.choice(ids, n, replace=False)
fp = sum(bool(validate_episode(eps[i], reg)) for i in clean_ids)
rows.append(dict(fault="(none: clean episodes)", n=n, flagged=fp, correct_code=None))
for f in FAULTS:
    chosen = rng.choice(ids, n, replace=False)
    flagged = correct = 0
    for i in chosen:
        issues = set(validate_episode(inject(eps[i], f, rng), reg))
        flagged += bool(issues)
        correct += bool(issues & EXPECTED[f])
    rows.append(dict(fault=f, n=n, flagged=flagged, correct_code=correct))

print(f"{'fault':28s} {'flagged':>8s} {'correct code':>13s}")
for r in rows:
    print(f"{r['fault']:28s} {r['flagged']:>6d}/{r['n']}  {'' if r['correct_code'] is None else str(r['correct_code'])+'/'+str(r['n'])}")
(ROOT / "results" / "validator_benchmark.json").write_text(json.dumps(rows, indent=2))
write_manifest("validate_benchmark", dict(max_joint_step_threshold=reg["max_joint_step"]))

# ---- Sensitivity sweep: how subtle can a fault be before the validator misses it? ----
from robopipe.dataset import Q
sens = {}
def sweep(name, values, apply, expected):
    out = {}
    for v in values:
        hit = 0
        for i in rng.choice(ids, n, replace=False):
            hit += bool(set(validate_episode(apply(eps[i].copy(), v), reg)) & expected)
        out[str(v)] = hit / n
    sens[name] = out

def spike(df, mag):
    r = int(rng.integers(5, len(df) - 5)); c_ = Q[int(rng.integers(0, 5))]
    df.iloc[r, df.columns.get_loc(c_)] += rng.choice([-1, 1]) * mag
    return df
def rate(df, ratio):
    df["timestamp"] = df["timestamp"] / ratio
    return df
def drop(df, k):
    s = int(rng.integers(5, len(df) - k - 5))
    return df.drop(df.index[s : s + k])
sweep("joint_spike_magnitude_rad", [0.02, 0.05, 0.1, 0.2, 0.5], spike, {"JOINT_JUMP"})
sweep("sampling_rate_ratio", [1.02, 1.05, 1.1, 1.5], rate, {"SAMPLING_RATE_MISMATCH"})
sweep("dropped_frames", [1, 2, 3], drop, {"TIMESTAMP_GAP", "FRAME_INDEX_GAP"})
print("\nSensitivity (fraction detected):")
for k, v in sens.items():
    print(" ", k, v)
(ROOT / "results" / "validator_sensitivity.json").write_text(json.dumps(sens, indent=2))
