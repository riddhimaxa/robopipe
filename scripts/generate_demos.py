"""Generate expert demos: training set, fault-benchmark clean set, held-out test targets."""
import json
from common import ROOT, cfg, gen_episodes, write_manifest, np
from robopipe import dataset
from robopipe.demos import sample_target
from robopipe.sim import ReachEnv

c = cfg()
env = ReachEnv()
train = gen_episodes(env, c["train_episodes"], c["data_seeds"]["train"])
bench = gen_episodes(env, c["faultbench_clean_episodes"], c["data_seeds"]["faultbench"])
dataset.save(dataset.episodes_to_frame(train), ROOT / "data" / "train")
dataset.save(dataset.episodes_to_frame(bench), ROOT / "data" / "faultbench_clean")
rng = np.random.default_rng(c["data_seeds"]["test"])
targets = np.array([sample_target(env, rng) for _ in range(c["test_targets"])])
np.save(ROOT / "data" / "test_targets.npy", targets)
steps = np.concatenate([np.abs(np.diff(e["q"], axis=0)).max(axis=1) for e in train])
stats = dict(max_joint_step_clean=float(steps.max()),
             expert_final_error_mean_m=float(np.mean([e["final_error"] for e in train])))
(ROOT / "data" / "stats.json").write_text(json.dumps(stats, indent=2))
write_manifest("generate_demos", dict(stats=stats,
    train_sha256=dataset.sha256(ROOT / "data/train/frames.parquet")))
print(stats)
