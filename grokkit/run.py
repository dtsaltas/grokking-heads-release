"""Job runner.

    python -m grokkit.run mvp list                     # the MVP stages, how many runs are done
    python -m grokkit.run mvp go 0 --workers 4         # run one MVP stage (resumable)
    python -m grokkit.run list                         # the FULL plan (all experiments)
    python -m grokkit.run go E3 --workers 4            # one full experiment (resumable)
    python -m grokkit.run go E0 --limit 4 --workers 1 --verbose        # smoke test
    python -m grokkit.run go E3 --where n_heads=1,8    # subset by config field

Results: runs/<EXP>/<run_id>.json (one file per run, written atomically).
Re-running the same command only runs what is missing.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import time
from pathlib import Path

from .config import Config
from .experiments import EXPERIMENTS, MVP_STAGES, mvp_configs


def _worker(args):
    cfg_d, out_dir = args
    import torch
    torch.set_num_threads(1)
    from .train import train_run
    cfg = Config.from_dict(cfg_d)
    res = train_run(cfg, out_dir=out_dir)
    s = res["summary"]
    return res["run_id"], cfg.arm, cfg.seed, s["grok_step"], s["censored"], s["wall_s"]


def _matches(cfg: Config, where: dict) -> bool:
    c = cfg.resolved()
    for k, vals in where.items():
        if str(getattr(c, k)) not in vals:
            return False
    return True


def _pending(cfgs, out_dir: Path, limit=None):
    ids = [c.run_id() for c in cfgs]
    assert len(set(ids)) == len(ids), "duplicate run ids in experiment definition"
    todo = [c for c in cfgs if not (out_dir / f"{c.run_id()}.json").exists()]
    todo.sort(key=lambda c: -c.max_steps)             # long jobs first
    return todo[:limit] if limit else todo


def select_jobs(exp: str, out_root: Path, where: dict, limit: int | None):
    cfgs = [c for c in EXPERIMENTS[exp]() if _matches(c, where)]
    out_dir = out_root / exp
    return cfgs, _pending(cfgs, out_dir, limit), out_dir


def _run_jobs(todo, out_dir: Path, workers: int, verbose: bool, label: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(c.to_dict(), str(out_dir)) for c in todo]
    t0 = time.time()
    if workers <= 1:
        from .train import train_run
        for i, (cd, od) in enumerate(jobs, 1):
            cfg = Config.from_dict(cd)
            r = train_run(cfg, out_dir=od, verbose=verbose)["summary"]
            print(f"[{label} {i}/{len(jobs)}] {cfg.arm} seed={cfg.seed} grok={r['grok_step']} "
                  f"cens={r['censored']} wall={r['wall_s']}s", flush=True)
        return
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers) as pool:
        for i, (rid, arm, seed, g, cens, wall) in enumerate(pool.imap_unordered(_worker, jobs), 1):
            el = time.time() - t0
            eta = el / i * (len(jobs) - i)
            print(f"[{label} {i}/{len(jobs)}] {arm} seed={seed} grok={g} cens={cens} wall={wall}s "
                  f"| elapsed {el/60:.1f}m eta {eta/60:.1f}m", flush=True)


def cmd_list(_):
    tot_runs = tot_steps = 0
    print(f"{'exp':6s} {'runs':>6s} {'max steps (sum)':>16s}   description")
    for name, fn in EXPERIMENTS.items():
        cfgs = fn()
        steps = sum(c.max_steps for c in cfgs)
        tot_runs += len(cfgs); tot_steps += steps
        doc = (fn.__doc__ or "").strip().splitlines()[0] if fn.__doc__ else ""
        print(f"{name:6s} {len(cfgs):6d} {steps:16,d}   {doc}")
    print(f"{'TOTAL':6s} {tot_runs:6d} {tot_steps:16,d}   (upper bound; runs stop at grokking)")


def cmd_go(a):
    where = {}
    for item in a.where or []:
        k, v = item.split("=", 1)
        where[k] = set(v.split(","))
    cfgs, todo, out_dir = select_jobs(a.exp, Path(a.out), where, a.limit)
    print(f"{a.exp}: {len(cfgs)} selected, {len(cfgs) - len(todo)} done/skipped, "
          f"{len(todo)} to run, workers={a.workers}", flush=True)
    if a.dry_run or not todo:
        return
    _run_jobs(todo, out_dir, a.workers, a.verbose, a.exp)


def cmd_mvp(a):
    out_root = Path(a.out)
    if a.action == "list":
        print(f"{'stage':5s} {'exp':5s} {'runs':>5s} {'done':>5s} {'max steps':>12s}   why")
        tr = td = ts = 0
        for st in MVP_STAGES:
            _, cfgs = mvp_configs(st["id"])
            done = sum((out_root / st["exp"] / f"{c.run_id()}.json").exists() for c in cfgs)
            steps = sum(c.max_steps for c in cfgs)
            tr += len(cfgs); td += done; ts += steps
            print(f"{st['id']:5s} {st['exp']:5s} {len(cfgs):5d} {done:5d} {steps:12,d}   {st['why']}")
        print(f"{'':5s} {'TOTAL':5s} {tr:5d} {td:5d} {ts:12,d}   (upper bound; runs stop at grokking)")
        return
    st, cfgs = mvp_configs(a.stage)
    out_dir = out_root / st["exp"]
    todo = _pending(cfgs, out_dir, a.limit)
    print(f"MVP stage {st['id']} ({st['exp']}): {len(cfgs)} runs, {len(cfgs) - len(todo)} done, "
          f"{len(todo)} to run, workers={a.workers}\n  {st['why']}", flush=True)
    if a.dry_run or not todo:
        return
    _run_jobs(todo, out_dir, a.workers, a.verbose, f"MVP{st['id']}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="grokkit.run")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list").set_defaults(fn=cmd_list)
    g = sub.add_parser("go")
    g.add_argument("exp", choices=list(EXPERIMENTS))
    g.add_argument("--workers", type=int, default=4)
    g.add_argument("--out", default="runs")
    g.add_argument("--limit", type=int, default=None)
    g.add_argument("--where", nargs="*", help="filters like n_heads=1,8 frac=0.25")
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--verbose", action="store_true")
    g.set_defaults(fn=cmd_go)
    m = sub.add_parser("mvp", help="run the minimum viable paper's stages")
    m.add_argument("action", choices=["list", "go"])
    m.add_argument("stage", nargs="?", choices=[s["id"] for s in MVP_STAGES])
    m.add_argument("--workers", type=int, default=4)
    m.add_argument("--out", default="runs")
    m.add_argument("--limit", type=int, default=None)
    m.add_argument("--dry-run", action="store_true")
    m.add_argument("--verbose", action="store_true")
    m.set_defaults(fn=cmd_mvp)
    a = ap.parse_args(argv)
    if a.cmd == "mvp" and a.action == "go" and not a.stage:
        ap.error("mvp go needs a stage id (see `mvp list`)")
    a.fn(a)


if __name__ == "__main__":
    main()
