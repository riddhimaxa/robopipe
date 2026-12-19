import numpy as np

from .sim import EPISODE_STEPS

SUCCESS_RADIUS = 0.02  # m


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return float(c - h), float(c + h)


def rollout(env, policy, target):
    env.reset()
    for t in range(EPISODE_STEPS):
        obs = env.observe()
        env.step(policy.act(obs["q"], target, t / EPISODE_STEPS))
    return float(np.linalg.norm(env.observe()["ee_pos"] - target))


def evaluate(env, policy, targets):
    errs = np.array([rollout(env, policy, t) for t in targets])
    return errs, int((errs < SUCCESS_RADIUS).sum())
