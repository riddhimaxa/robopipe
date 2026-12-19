import json, pathlib, subprocess, sys
import numpy as np, yaml, mujoco, pandas

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def cfg():
    return yaml.safe_load((ROOT / "config.yaml").read_text())


def gen_episodes(env, n, seed):
    from robopipe.demos import record_episode, sample_target
    rng = np.random.default_rng(seed)
    eps = []
    while len(eps) < n:
        ep = record_episode(env, sample_target(env, rng), len(eps))
        if ep["final_error"] < 0.01:  # keep only successful expert demos
            eps.append(ep)
    return eps


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "no-git"


def write_manifest(name, extra):
    d = dict(script=name, git_commit=git_commit(), numpy=np.__version__, mujoco=mujoco.__version__,
             pandas=pandas.__version__, python=sys.version.split()[0], config=cfg())
    d.update(extra)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"manifest_{name}.json").write_text(json.dumps(d, indent=2))
