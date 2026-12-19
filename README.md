# robopipe — robot demo data validation + reproducible policy evaluation (MuJoCo)

A small, fully reproducible pipeline for the part of robot learning that usually breaks silently: **data quality**.
It simulates a robot arm in MuJoCo, records expert demonstrations in a LeRobot-style format, validates them
automatically (units, timestamps, sampling rate, quaternion order, FK consistency), and measures how data faults
affect a behaviour-cloning policy, with seeds, config tracking and confidence intervals.

* Arm: SO-ARM100 model from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (Apache-2.0, in `assets/`)
* Task: reach a 3-D target with the end effector (20 Hz control, 80 steps)
* Everything is NumPy + MuJoCo. The MLP policy is written from scratch (manual backprop + Adam).

## Results (all numbers reproduced by `./run_all.sh`)

**1. Forward kinematics.** A NumPy FK built from the MuJoCo model tree matches MuJoCo's own poses to ~1e-15 (tested).

**2. Validator benchmark** — 100 clean episodes (0 false alarms) and 100 episodes per injected fault:

| Injected fault | Flagged | Correct issue code |
|---|---|---|
| NaN values | 100/100 | 100/100 |
| Dropped frames | 100/100 | 100/100 |
| Sampling-rate mismatch (30 Hz logged as 20 Hz) | 100/100 | 100/100 |
| Duplicate timestamps | 100/100 | 100/100 |
| Joint angles in degrees instead of radians | 100/100 | 100/100 |
| Quaternion order xyzw written as wxyz | 100/100 | 100/100 |
| Single-frame joint spike (0.5–1.5 rad) | 100/100 | 100/100 |

These faults are deliberately blatant. The sensitivity sweep shows where the validator stops working:
joint spikes of 0.02 rad are **missed** (threshold 0.05 rad), 0.05 rad and above are caught; a 2% or 5% sampling-rate error
is **missed**, 10% is caught; dropping even a single frame is caught.

**3. Effect of bad data on a behaviour-cloning policy** (5 training seeds × 100 held-out targets; success = end effector within 2 cm):

| Training data | Episodes | Success (mean ± std over seeds) | Pooled 95% Wilson CI | Median final error |
|---|---|---|---|---|
| Clean | 300 | 92.4% ± 2.1 | [89.7, 94.4] | 0.72 cm |
| 30% faulty episodes, unfiltered | 300 | 5.6% ± 3.4 | [3.9, 8.0] | 5.01 cm |
| 30% faulty, **validator-filtered** | 210 | 89.6% ± 2.9 | [86.6, 92.0] | 0.92 cm |

Scripted expert on the same targets: 98.0% success. The validator removed all 90 faulty episodes with 0 false positives.
Filtering recovers most of the lost performance but not all of it, partly because it also discards a third of the data.

## Run it

```bash
pip install -r requirements.txt
./run_all.sh        # generates data, runs the validator benchmark, trains/evaluates policies
pytest              # 7 tests: FK vs MuJoCo, validator, fault injection, stats, determinism
```

Settings live in `config.yaml`. Each script writes `results/manifest_*.json` (git commit, library versions,
config, dataset SHA-256) so a result can be traced to the exact code and data that produced it.

## Layout

```
robopipe/fk.py        batched NumPy forward kinematics from the MuJoCo model tree
robopipe/sim.py       reach environment (SO-ARM100, position control)
robopipe/demos.py     damped-least-squares IK expert + min-jerk trajectories
robopipe/dataset.py   LeRobot-style parquet + meta/info.json (units, fps, quaternion order)
robopipe/validate.py  validation checks and issue codes
robopipe/faults.py    fault injection used to benchmark the validator
robopipe/bc.py        NumPy MLP behaviour cloning
robopipe/evalstats.py rollouts, success rate, Wilson confidence intervals
```

## Limitations (read before citing any number)

* Simulation only; no real hardware, so no sim-to-real or system identification yet.
* The task is point reaching, not grasping or manipulation, and the policy is a small MLP, not a VLA.
* Faults are injected by me, so the validator's recall measures what I thought to inject. Thresholds come from
  joint limits and the clean data's maximum per-frame joint step (×2), not from a hardware spec.
* The policy gets an episode-phase input, which makes this easier than a pure state-based policy.
* The 30%-faulty collapse mixes three fault types; I have not yet ablated them one at a time, so I can't say which
  one causes it. Degrees-instead-of-radians is my guess.
* The dataset format is LeRobot-*style*, not loadable by `LeRobotDataset` as is.
* 2% of scripted expert runs miss the 1 cm bar and are dropped when building the training set.

## Next steps

PyTorch port of the policy, action chunking and a diffusion/flow-matching head, per-fault ablations,
LeRobotDataset v3 export, and system identification of actuator gains/damping against a real arm.
