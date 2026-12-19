import sys, pathlib
import mujoco, numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from robopipe.sim import ReachEnv
from robopipe.fk import mat_to_quat_wxyz, quat_to_mat
from robopipe.demos import record_episode, sample_target
from robopipe import dataset
from robopipe.faults import FAULTS, inject
from robopipe.validate import make_registry, validate_episode
from robopipe.evalstats import wilson
from robopipe.bc import Policy, make_xy

env = ReachEnv()
rng0 = np.random.default_rng(0)
eps = [record_episode(env, sample_target(env, rng0), i) for i in range(6)]
df = dataset.episodes_to_frame(eps)
reg = make_registry(env, dataset.info(), max_step=0.05)
ep0 = df[df.episode_index == 0].reset_index(drop=True)


def test_fk_matches_mujoco():
    rng = np.random.default_rng(1)
    d = mujoco.MjData(env.m)
    for _ in range(100):
        q = rng.uniform(env.q_lo, env.q_hi)
        d.qpos[:5] = q
        mujoco.mj_kinematics(env.m, d)
        p, R = env.fk.fk(q[None])
        assert np.allclose(p[0], d.xpos[env.ee], atol=1e-9)
        assert np.allclose(R[0], d.xmat[env.ee].reshape(3, 3), atol=1e-9)


def test_quat_roundtrip():
    q = np.array([[0.5, 0.5, 0.5, 0.5], [0.9239, 0.3827, 0.0, 0.0]])
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    assert np.allclose(mat_to_quat_wxyz(quat_to_mat(q)), q, atol=1e-6)


def test_expert_reaches_most_targets():
    rng = np.random.default_rng(5)
    errs = [record_episode(env, sample_target(env, rng), i)["final_error"] for i in range(40)]
    assert np.mean(np.array(errs) < 0.02) >= 0.9


def test_clean_episodes_pass_validation():
    for _, g in df.groupby("episode_index"):
        assert validate_episode(g.reset_index(drop=True), reg) == []


def test_each_fault_is_flagged():
    rng = np.random.default_rng(2)
    for f in FAULTS:
        assert validate_episode(inject(ep0, f, rng), reg), f


def test_wilson_interval_contains_estimate():
    lo, hi = wilson(90, 100)
    assert lo < 0.9 < hi and 0 <= lo and hi <= 1


def test_training_is_deterministic():
    X, Y = make_xy(df)
    a = Policy(seed=3, epochs=2).fit(X, Y)
    b = Policy(seed=3, epochs=2).fit(X, Y)
    assert all(np.array_equal(u, v) for u, v in zip(a.net.W, b.net.W))
