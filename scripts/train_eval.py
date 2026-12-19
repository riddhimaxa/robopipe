"""Train BC on clean / corrupted / validator-filtered data; evaluate over seeds with Wilson CIs."""
import json, time
from common import ROOT, cfg, write_manifest, np
import pandas as pd
from robopipe import dataset
from robopipe.bc import Policy, make_xy
from robopipe.evalstats import evaluate, wilson
from robopipe.faults import inject
from robopipe.sim import ReachEnv
from robopipe.validate import make_registry, validate_episode

c = cfg()
env = ReachEnv()
df, info = dataset.load(ROOT / "data" / "train")
stats = json.loads((ROOT / "data" / "stats.json").read_text())
reg = make_registry(env, info, max_step=2 * stats["max_joint_step_clean"])
targets = np.load(ROOT / "data" / "test_targets.npy")
eps = {int(k): g.reset_index(drop=True) for k, g in df.groupby("episode_index")}
ids = np.array(sorted(eps))

# Build the corrupted dataset: disjoint random episode subsets get one fault each
rng = np.random.default_rng(c["data_seeds"]["corruption"])
perm = rng.permutation(ids)
corrupted, pos, labels = dict(eps), 0, {}
for fault, frac in c["corruption_fractions"].items():
    k = int(round(frac * len(ids)))
    for i in perm[pos : pos + k]:
        corrupted[int(i)] = inject(eps[int(i)], fault, rng)
        labels[int(i)] = fault
    pos += k
flags = {i: validate_episode(g, reg) for i, g in corrupted.items()}
caught = sum(bool(flags[i]) for i in labels)
false_pos = sum(bool(flags[i]) for i in ids if int(i) not in labels)
filtered = {i: g for i, g in corrupted.items() if not flags[i]}
print(f"corrupted episodes: {len(labels)}/{len(ids)}; validator caught {caught}; false positives {false_pos}; kept {len(filtered)}")

from robopipe.demos import record_episode
exp_err = np.array([record_episode(env, t, 0)["final_error"] for t in targets])
expert = dict(success=float((exp_err < 0.02).mean()), median_final_error_cm=float(np.median(exp_err) * 100))
print(f"scripted expert on the same test targets: success={expert['success']:.3f} median_err={expert['median_final_error_cm']:.2f}cm")

conditions = {
    "clean (no faults)": eps,
    "corrupted (30% faulty, unfiltered)": corrupted,
    "corrupted + validator filter": filtered,
}
results = {}
for name, data in conditions.items():
    frame = pd.concat(data.values(), ignore_index=True)
    X, Y = make_xy(frame)
    per_seed, k_tot, n_tot, all_err = [], 0, 0, []
    t0 = time.time()
    for s in c["policy_seeds"]:
        pol = Policy(seed=s).fit(X, Y)
        errs, k = evaluate(env, pol, targets)
        per_seed.append(k / len(targets)); k_tot += k; n_tot += len(targets); all_err += list(errs)
    lo, hi = wilson(k_tot, n_tot)
    results[name] = dict(episodes=len(data), success_mean=float(np.mean(per_seed)), success_std=float(np.std(per_seed)),
                         per_seed=per_seed, pooled_ci95=[lo, hi], median_final_error_cm=float(np.median(all_err) * 100))
    print(f"{name:38s} eps={len(data):3d} success={np.mean(per_seed):.3f}±{np.std(per_seed):.3f} "
          f"CI95=[{lo:.3f},{hi:.3f}] median_err={np.median(all_err)*100:.2f}cm  ({time.time()-t0:.0f}s)")

results["_scripted_expert"] = expert
results["_validator_on_training_corruption"] = dict(corrupted=len(labels), caught=caught, false_positives=false_pos)
(ROOT / "results" / "policy_ablation.json").write_text(json.dumps(results, indent=2))
write_manifest("train_eval", dict(train_sha256=dataset.sha256(ROOT / "data/train/frames.parquet")))
