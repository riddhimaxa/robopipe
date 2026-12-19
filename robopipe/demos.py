"""Scripted expert (damped-least-squares IK + min-jerk trajectory) and demo recording."""
import mujoco
import numpy as np

from .sim import EPISODE_STEPS, MOTION_STEPS, ReachEnv

IK_JOINTS = 4  # position control uses Rotation, Pitch, Elbow, Wrist_Pitch
SAMPLE_SPREAD = np.array([0.8, 0.5, 0.5, 0.4, 0.0])  # rad, around the home pose


def sample_target(env, rng):
    """Sample a reachable target: the FK position of a random joint configuration."""
    q = env.home + rng.uniform(-1, 1, 5) * SAMPLE_SPREAD
    p, _ = env.fk.fk(q[None])
    return p[0]


def solve_ik(env, target, q0, iters=300, damping=1e-3, step=0.7):
    q = q0.copy()
    d = env.m_scratch
    jac = np.zeros((3, env.m.nv))
    for _ in range(iters):
        d.qpos[:5] = q
        mujoco.mj_forward(env.m, d)
        err = target - d.xpos[env.ee]
        if np.linalg.norm(err) < 1e-4:
            break
        mujoco.mj_jacBody(env.m, d, jac, None, env.ee)
        J = jac[:, :IK_JOINTS]
        dq = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(3), err)
        q[:IK_JOINTS] = np.clip(q[:IK_JOINTS] + step * dq, env.q_lo[:IK_JOINTS], env.q_hi[:IK_JOINTS])
    return q


def min_jerk(s):
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def record_episode(env, target, episode_index):
    """Roll out the expert. Returns a dict of per-frame arrays and the final reach error."""
    if not hasattr(env, "m_scratch"):
        import mujoco as _mj
        env.m_scratch = _mj.MjData(env.m)
    q_goal = solve_ik(env, target, env.home)
    env.reset()
    rows = {k: [] for k in ["q", "ee_pos", "ee_quat", "action"]}
    for t in range(EPISODE_STEPS):
        obs = env.observe()
        s = min_jerk(min(1.0, (t + 1) / MOTION_STEPS))
        action = env.home + s * (q_goal - env.home)
        for k in ("q", "ee_pos", "ee_quat"):
            rows[k].append(obs[k])
        rows["action"].append(action)
        env.step(action)
    final = env.observe()
    out = {k: np.array(v) for k, v in rows.items()}
    out["target"] = np.tile(target, (EPISODE_STEPS, 1))
    out["final_error"] = float(np.linalg.norm(final["ee_pos"] - target))
    return out
