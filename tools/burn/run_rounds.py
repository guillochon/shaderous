"""DAgger rounds on one GPU until a deadline, three training variants per round run side by side
(a small network leaves the GPU mostly idle: three jobs at once each ran about 15% slower than
one alone), the best of them, scored in float16 (score.py), the parent of the next round. A round
whose variants all score worse than their parent keeps the parent: repeated fine-tuning drifted
before (rounds 26 and 29).

    python run_rounds.py first_round deadline_epoch_s model.pt [model.pt ...]

The models given are scored and the best is the first parent. Variants:
  a  the rounds 27-29 recipe (teacher distillation unless BURN_TEACHER=-, weight averaging)
  b  a + the overshoot penalty (ow 20)
  c  b + the temperature slope (jw 1; needs tpairs.npz)
  d  a at a fifth of the learning rate
  e  a with the parent as its teacher on states near each batch: learns the new states while
     keeping what the parent does well
  f  a with half of each batch from the latest three DAgger rounds' trajectories (train.py
     BURN_RECENT), the states the current model visits, not mostly older models'
  s  no training: the average of a's weights and the parent's (a model soup)
BURN_VARIANTS chooses them (default a,b,c; 2026-12-01, for the residual 128x10, a,d,e,f,s: b and
c scored 0.23-0.27 against a's 0.196-0.228 in rounds 70-73).
Each round writes round_<r>.json: every variant's scores, the choice, and the time it took.
BURN_VARIANTS (comma-separated letters) keeps only some variants; BURN_UNROLL sets the weight of
the unrolled term (default 0). A round whose DAgger data
(data/dagger_<r>.npz) already exists skips its burn, so a run can be restarted mid-round.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
PY = sys.executable
# Each variant: train.py's overshoot penalty and temperature-slope weight, and what differs from a.
ALL_VARIANTS = {
    "a": {"ow": "0", "jw": "0"},
    "b": {"ow": "20", "jw": "0"},
    "c": {"ow": "20", "jw": "1"},
    "d": {"ow": "0", "jw": "0", "lr_scale": 0.2},
    "e": {"ow": "0", "jw": "0", "teacher": "parent"},
    "f": {"ow": "0", "jw": "0", "env": {"BURN_RECENT": "0.5"}},
}
# BURN_VARIANTS=a,d,s (say) runs only those; s (the soup of a and the parent) needs a.
CHOSEN = os.environ.get("BURN_VARIANTS", "a,b,c").split(",")
VARIANTS = {k: v for k, v in ALL_VARIANTS.items() if k in CHOSEN}
SOUP = "s" in CHOSEN
# The teacher distilled from (train.py's teacher and teach arguments): BURN_TEACHER=- for none,
# as after a change to the reference burner's physics, which a teacher trained before it lacks.
TEACHER = os.environ.get("BURN_TEACHER", "aprox13_surrogate.pt")
TEACH = "0" if TEACHER == "-" else os.environ.get("BURN_TEACH", "1")
# The weight of train.py's unrolled term (BURN_UNROLL, default 0): stretches of 2 to 32 steps
# between two times of a reference trajectory, judged where they end, so that the model burns
# alike whatever the step (Kushnir's test, stepscore.py).
UNROLL = os.environ.get("BURN_UNROLL", "0")
# The fine-tunes' peak learning rate (BURN_LR, default 5e-4).
LR = os.environ.get("BURN_LR", "5e-4")
# The network's size and kind (BURN_WIDTH, BURN_DEPTH, BURN_ARCH: the parent's; default 128 by 4,
# flow2f) and the models'
# name (BURN_PREFIX: model_<prefix>_<round><variant>.pt, default "dagger"), so that rounds of a
# larger network (a distillation teacher, 2026-11-30) run beside the shader's.
WIDTH = os.environ.get("BURN_WIDTH", "128")
DEPTH = os.environ.get("BURN_DEPTH", "4")
PREFIX = os.environ.get("BURN_PREFIX", "dagger")
ARCH = os.environ.get("BURN_ARCH", "flow2f")   # flow2fr: the residual burner


def metric(s):
    """What the simulator sees: the worst 1% of general rollouts, averaged over the 4 times."""
    return sum(s["general_p99"]) / len(s["general_p99"])


def run_all(cmds, logs, env=None):
    """Run the commands side by side; env one environment for all, or a list, one each."""
    envs = env if isinstance(env, list) else [env] * len(cmds)
    procs = [subprocess.Popen(c, cwd=HERE, stdout=open(HERE / log, "w"), stderr=subprocess.STDOUT, env=e)
             for c, log, e in zip(cmds, logs, envs)]
    return [p.wait() for p in procs]


def soup(parent, child, out):
    """The average of two models' weights (the same network, one fine-tuned from the other)."""
    import torch
    a, b = torch.load(HERE / parent), torch.load(HERE / child)
    state = {k: 0.5 * (a["state"][k] + b["state"][k]) for k in a["state"]}
    torch.save({**b, "state": state}, HERE / out)
    return out


def score_all(models, tag):
    outs = [f"score_{tag}_{Path(m).stem}.json" for m in models]
    run_all([[PY, "score.py", m, "--json", o] for m, o in zip(models, outs)], [o.replace(".json", ".log") for o in outs])
    scores = {}
    for m, o in zip(models, outs):
        try:
            scores[m] = json.load(open(HERE / o))[0]
        except (OSError, ValueError, IndexError):
            print(f"no score for {m}", flush=True)
    return scores


def main():
    r, deadline = int(sys.argv[1]), float(sys.argv[2])
    start = score_all(sys.argv[3:], "start")
    best = min(start, key=lambda m: metric(start[m]))
    best_score = start[best]
    print(f"start: {', '.join(f'{m} {metric(s):.3f}' for m, s in start.items())}; parent {best}", flush=True)
    last = 0.0
    while time.time() + last < deadline:
        t0 = time.time()
        # A round whose states are already burned (a run restarted mid-round) reuses them.
        if not (HERE / "data" / f"dagger_{r}.npz").exists():
            subprocess.run([PY, "dagger.py", best, str(r)], cwd=HERE, stdout=open(HERE / f"dagger_{r}.log", "w"), stderr=subprocess.STDOUT)
        env = dict(os.environ, BURN_NO_ROLLOUT="1")
        models, cmds, envs = [], [], []
        for i, (v, spec) in enumerate(VARIANTS.items()):
            if spec["jw"] != "0" and not (HERE / "tpairs.npz").exists():
                continue
            m = f"model_{PREFIX}_{r}{v}.pt"
            models.append(m)
            lr = f"{float(LR) * spec.get('lr_scale', 1):g}"
            teacher, teach = (best, "1") if spec.get("teacher") == "parent" else (TEACHER, TEACH)
            cmds.append([PY, "train.py", "30000", WIDTH, DEPTH, "4", m, "0.3", "0.2", ARCH, "1", best, UNROLL, lr,
                         "1", "0.3", str(10 * r + i), teacher, teach, spec["ow"], spec["jw"]])
            envs.append(dict(env, **spec.get("env", {})))
        codes = run_all(cmds, [f"train_{PREFIX}_{Path(m).stem[len(f'model_{PREFIX}_'):]}.log" for m in models], envs)
        models = [m for m, c in zip(models, codes) if c == 0 and (HERE / m).exists()]
        if SOUP and f"model_{PREFIX}_{r}a.pt" in models:
            models.append(soup(best, f"model_{PREFIX}_{r}a.pt", f"model_{PREFIX}_{r}s.pt"))
        scores = score_all(models, str(r))
        pick = min(scores, key=lambda m: metric(scores[m])) if scores else None
        keep = pick is None or metric(scores[pick]) >= metric(best_score)
        summary = {"round": r, "parent": best, "parent_metric": metric(best_score),
                   "scores": scores, "pick": pick, "kept_parent": keep, "seconds": time.time() - t0}
        if not keep:
            best, best_score = pick, scores[pick]
        json.dump(summary, open(HERE / f"round_{r}.json", "w"), indent=1)
        print(f"round {r}: " + ", ".join(f"{m} {metric(s):.3f}" for m, s in scores.items())
              + f"; parent now {best} ({time.time() - t0:.0f} s)", flush=True)
        last = time.time() - t0
        r += 1
    print("deadline: stopping", flush=True)


if __name__ == "__main__":
    main()
