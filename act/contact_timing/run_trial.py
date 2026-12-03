from pathlib import Path
import argparse, json, time
from collections import Counter
import numpy as np
from backend import ROOT, Replay, save_rows
from planner import beam_search, violations, protected

p = argparse.ArgumentParser()
p.add_argument("--task", required=True)
p.add_argument("--seed", type=int, required=True)
p.add_argument("--method", choices=["B0", "B1", "B2", "B3", "B4", "B5"], required=True)
p.add_argument("--output", default="pilot")
p.add_argument("--max-commands", type=int, default=0)
p.add_argument("--horizon", type=int, default=2)
p.add_argument("--width", type=int, default=2)
p.add_argument("--diagnostic-operating-caps-off", action="store_true")
p.add_argument("--calibration", default="calibration.json")
p.add_argument("--native-until-stable", action="store_true")
args = p.parse_args()
cal = json.loads((ROOT / args.calibration).read_text())[args.task]
out = ROOT / args.output / args.task / f"seed_{args.seed}" / args.method
out.mkdir(parents=True, exist_ok=False)
r = Replay(args.task, args.seed, cal)
start = time.perf_counter()
plans = []
holds = []
success = False
stop = "targets_exhausted"
rejections = Counter()
actual_bad = Counter()
adaptive_start = None
try:
    limit = args.max_commands or len(r.actions)
    for i in range(limit):
        last = r.sensor["last"]
        if (
            args.native_until_stable
            and adaptive_start is None
            and last
            and last["mode"] == "Stable"
        ):
            adaptive_start = i
        native_prefix = args.native_until_stable and adaptive_start is None
        if native_prefix:
            hold = 25
        elif args.method in ["B4", "B5"]:
            plan = beam_search(
                r,
                i,
                transition=args.method == "B5",
                force=True,
                horizon=args.horizon,
                width=args.width,
                operating_caps=not args.diagnostic_operating_caps_off,
            )
            plans.append(dict(index=i, **plan))
            rejections.update(plan["rejected_tick_reasons"])
            if plan["hold"] is None:
                stop = "infeasible_in_search"
                break
            hold = plan["hold"]
        else:
            hold = 25 if args.method == "B0" else 13
            near = last and (last["distance"] < 0.06 or last["contact"])
            if args.method == "B2" and near:
                hold = 25
            if (
                args.method == "B3"
                and near
                and not last["force_required"]
                and not last["release_phase"]
            ):
                hold = 25
            if protected(r, i):
                hold = max(hold, 25)
        rows = r.command(i, hold, truth=True)
        holds.append(hold)
        bad = violations(
            rows, cal, transition=args.method == "B5", force=args.method in ["B4", "B5"]
        )
        actual_bad.update(bad)
        enforced = violations(
            rows,
            cal,
            args.method == "B5",
            args.method in ["B4", "B5"],
            operating_caps=not args.diagnostic_operating_caps_off,
        )
        if args.method in ["B4", "B5"] and not native_prefix and enforced:
            stop = "executed_constraint_violation"
            break
        if r.success():
            success = True
            stop = "success"
            break
        if i % 32 == 0:
            print(
                args.task,
                args.seed,
                args.method,
                i,
                "sim",
                len(r.rows) * r.dt,
                "mode",
                r.sensor["mode"],
                flush=True,
            )
    # Common terminal settling budget; the last goal is held without re-decoding a delta action.
    if not success and len(holds) == len(r.actions):
        for _ in range(10):
            if args.method in ["B4", "B5"]:
                snapshot = r.snapshot()
                candidate = r.command(len(r.actions) - 1, 25, predict=True, hold=True)
                bad = violations(
                    candidate,
                    cal,
                    args.method == "B5",
                    True,
                    operating_caps=not args.diagnostic_operating_caps_off,
                )
                r.restore(snapshot)
                if bad:
                    rejections.update(bad)
                    stop = "terminal_infeasible"
                    break
            rows = r.command(len(r.actions) - 1, 25, truth=True, hold=True)
            if r.success():
                success = True
                stop = "terminal_success"
                break
    if r.rows:
        save_rows(out / "signals.npz", r.rows)
    summary = dict(
        task=args.task,
        seed=args.seed,
        method=args.method,
        success=success,
        stop_reason=stop,
        simulated_seconds=len(r.rows) * r.dt,
        completed_commands=len(holds),
        total_commands=len(r.actions),
        holds=holds,
        native_success=r.meta["success"],
        native_seconds=r.meta["simulated_seconds"],
        first_success_seconds=len(r.rows) * r.dt if success else None,
        planning_seconds=sum(x["planning_seconds"] for x in plans),
        planning_calls=len(plans),
        expanded=sum(x["expanded"] for x in plans),
        rejection_tick_reasons=dict(rejections),
        executed_constraint_violations=dict(actual_bad),
        wall_seconds=time.perf_counter() - start,
        numerical_warnings=[int(w.number) for w in r.d.warning if w.number],
        diagnostic_operating_caps_off=args.diagnostic_operating_caps_off,
        calibration_file=args.calibration,
        native_until_stable=args.native_until_stable,
        adaptive_start_command=adaptive_start,
        method_scope="B0 native; B1 uniform; B2 contact-region slowdown; B3 transition-only heuristic; B4 force beam; B5 transition+force beam. These labels belong only to this experiment.",
        planning_scope="Receding horizon integer beam; fixed OSC goals; full simulator state/geometry as model input, causal force residuals and privileged pair association; finite +/-20% friction scenarios; no worst-case guarantee.",
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "plans.json").write_text(json.dumps(plans, indent=2))
    print("COMPLETE", json.dumps({k: v for k, v in summary.items() if k != "holds"}), flush=True)
finally:
    r.close()
