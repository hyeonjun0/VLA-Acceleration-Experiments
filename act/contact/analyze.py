"""Freeze seed-0 thresholds, evaluate seeds 1/2, and export metrics/figures."""

from pathlib import Path
import argparse, json, csv, hashlib, sys, os
import numpy as np
from detector import detect, LENGTH

SCALE = np.array([1, 1, 1, 1 / LENGTH, 1 / LENGTH, 1 / LENGTH])


def division(a, b):
    return float(a / b) if b else None


def intervals(mask):
    edge = np.diff(np.r_[False, mask, False].astype(int))
    return list(zip(np.flatnonzero(edge == 1), np.flatnonzero(edge == -1)))


def metrics(pred, truth, valid, dt):
    p = pred[valid]
    t = truth[valid]
    tp = int(np.sum(p & t))
    fp = int(np.sum(p & ~t))
    fn = int(np.sum(~p & t))
    tn = int(np.sum(~p & ~t))
    # Event score: true contacts lasting at least 10ms. A prediction already on
    # before onset is counted as pre-active, not as a new successful detection.
    events = []
    for start, end in intervals(truth & valid):
        if end - start < 5:
            continue
        preactive = bool(start and pred[start - 1])
        hits = np.flatnonzero(pred[start:end])
        found = len(hits) > 0
        events.append(
            dict(
                start_s=float(start * dt),
                duration_s=float((end - start) * dt),
                detected=bool(found and not preactive),
                preactive=preactive,
                delay_ms=float((hits[0] + 1) * dt * 1000) if found and not preactive else None,
            )
        )
    delays = [x["delay_ms"] for x in events if x["detected"]]
    return dict(
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        precision=division(tp, tp + fp),
        recall=division(tp, tp + fn),
        f1=division(2 * tp, 2 * tp + fp + fn),
        false_positive_rate=division(fp, fp + tn),
        positive_seconds=float(np.sum(t) * dt),
        total_seconds=float(len(t) * dt),
        false_alarm_starts=sum(
            1 for i in np.flatnonzero(np.diff(np.r_[False, p].astype(int)) == 1) if not t[i]
        ),
        events=len(events),
        detected_events=sum(x["detected"] for x in events),
        preactive_events=sum(x["preactive"] for x in events),
        onset_delay_median_ms=float(np.median(delays)) if delays else None,
        event_details=events,
    )


def pooled(records, key):
    z = {
        k: sum(r[key][k] for r in records)
        for k in [
            "tp",
            "fp",
            "fn",
            "tn",
            "events",
            "detected_events",
            "preactive_events",
            "false_alarm_starts",
        ]
    }
    tp, fp, fn, tn = [z[k] for k in ["tp", "fp", "fn", "tn"]]
    z.update(
        precision=division(tp, tp + fp),
        recall=division(tp, tp + fn),
        f1=division(2 * tp, 2 * tp + fp + fn),
        false_positive_rate=division(fp, fp + tn),
    )
    delays = [
        e["delay_ms"] for r in records for e in r[key]["event_details"] if e["delay_ms"] is not None
    ]
    z["onset_delay_median_ms"] = float(np.median(delays)) if delays else None
    return z


def main(root):
    out = root / "analysis_v2"
    out.mkdir(exist_ok=True)
    calibrations = {}
    summaries = []
    plot_inputs = []
    for task in ["OpenDrawer", "TurnOnMicrowave"]:
        path = root / "native_pilot_v2" / task / "seed_0/signals.npz"
        cal = dict(np.load(path))
        no_contact = (
            (cal["truth_max_point_N"] <= 0.1)
            & (cal["truth_other_arm_N"] <= 0.1)
            & cal["observable"]
        )
        # Require 50ms continuously free before calibrating the filtered noise
        # floor; contact-release filter tails are not free-space sensor noise.
        free = (
            np.convolve(no_contact.astype(int), np.ones(26, dtype=int), "full")[: len(no_contact)]
            == 26
        ) & (np.arange(len(cal["time"])) >= 50)
        if np.sum(free) < 100:
            raise ValueError("Insufficient no-contact calibration samples")
        offset = np.median(cal["wrench"][free], axis=0)
        _, scores = detect(cal["wrench"] - offset, 1e10, valid=cal["observable"])
        threshold = max(2.0, float(np.quantile(scores[free], 0.999)) + 1.0)
        calibrations[task] = dict(
            seed=0,
            no_contact_samples=int(np.sum(free)),
            offset=offset.tolist(),
            on_N_equivalent=threshold,
            off_N_equivalent=0.6 * threshold,
            rule="max(2 N-equivalent, noncontact score quantile .999 + 1); no eval tuning",
            input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )
    # Parameters are written before any held-out trajectory is loaded.
    (out / "calibration.json").write_text(json.dumps(calibrations, indent=2))
    for task in calibrations:
        c = calibrations[task]
        for seed in [1, 2]:
            folder = root / "native_pilot_v2" / task / f"seed_{seed}"
            data = dict(np.load(folder / "signals.npz"))
            source = json.loads((folder / "summary.json").read_text())
            if source["native_state_max_error"] > 1e-7 or source["numerical_warnings"]:
                raise ValueError("Invalid replay")
            wrench = data["wrench"] - np.asarray(c["offset"])
            pred, scores = detect(wrench, c["on_N_equivalent"], valid=data["observable"])
            truth_any = data["truth_max_point_N"] > 1.0
            truth_net = np.linalg.norm(data["truth_wrench"] * SCALE, axis=1) > 1.0
            valid = np.arange(len(pred)) >= 50
            residual_error = data["torque"] - data["truth_torque"]
            error = wrench - data["truth_wrench"]
            force_valid = valid & data["observable"]
            summary = dict(
                task=task,
                seed=seed,
                dt=source["dt"],
                source_success=source["source_success"],
                replay_success=source["success"],
                parity_error=source["native_state_max_error"],
                threshold=c["on_N_equivalent"],
                any_eef_contact=metrics(pred, truth_any, valid, source["dt"]),
                net_eef_load=metrics(pred, truth_net, valid, source["dt"]),
                observable_fraction=float(np.mean(data["observable"][valid])),
                joint_limit_ticks=int(np.sum(np.any(data["limit_rows"], axis=1) & valid)),
                force_rmse_N=float(np.sqrt(np.mean(np.sum(error[force_valid, :3] ** 2, axis=1)))),
                moment_rmse_Nm=float(np.sqrt(np.mean(np.sum(error[force_valid, 3:] ** 2, axis=1)))),
                residual_torque_rmse_Nm=float(
                    np.sqrt(np.mean(residual_error[valid][~data["limit_rows"][valid]] ** 2))
                ),
                unseparated_residual_rmse_Nm=float(np.sqrt(np.mean(residual_error[valid] ** 2))),
                force_abs_error_p50_p95_N=np.quantile(
                    np.linalg.norm(error[force_valid, :3], axis=1), [0.5, 0.95]
                ).tolist(),
                singular_min_p01=float(np.quantile(data["singular_min"][valid], 0.01)),
                estimator_ms_p50_p95=np.quantile(data["estimator_ms"], [0.5, 0.95]).tolist(),
                other_arm_contact_ticks=int(np.sum(data["truth_other_arm_N"] > 1.0)),
                cancellation_contact_ticks=int(np.sum(truth_any & ~truth_net & valid)),
            )
            summaries.append(summary)
            plot_inputs.append(
                (task, seed, data, wrench, scores, pred, truth_any, truth_net, c["on_N_equivalent"])
            )
            np.savez_compressed(
                out / f"{task}_seed{seed}_detection.npz",
                time=data["time"] - data["time"][0] + 0.002,
                estimated_wrench=wrench,
                truth_wrench=data["truth_wrench"],
                score=scores,
                predicted_contact=pred,
                truth_any=truth_any,
                truth_net=truth_net,
                valid=valid,
                observable=data["observable"],
            )
    result = dict(
        calibration_seeds=[0],
        evaluation_seeds=[1, 2],
        evaluation_episodes=4,
        native_physics_dt=0.002,
        warmup_seconds=0.1,
        truth_point_threshold_N=1.0,
        truth_net_threshold_N_equivalent=1.0,
        temporal_protocol="Estimate interval k only after encoders at k+1; onset latency includes one physics tick",
        protocol_note="V2 mechanism fix evaluated on the same pilot episodes; exploratory, not fresh held-out confirmation. Unknowns count as no positive prediction in primary metrics.",
        primary="Any external gripper contact point >1N; net EEF load >1N-equivalent reported separately",
        any_eef_contact=pooled(summaries, "any_eef_contact"),
        net_eef_load=pooled(summaries, "net_eef_load"),
        episodes=summaries,
    )
    (out / "results.json").write_text(json.dumps(result, indent=2))
    with (out / "metrics.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "task",
                "seed",
                "truth",
                "precision",
                "recall",
                "f1",
                "fpr",
                "onset_delay_ms",
                "threshold_Neq",
                "force_rmse_N",
            ]
        )
        for r in summaries:
            for key in ["any_eef_contact", "net_eef_load"]:
                m = r[key]
                writer.writerow(
                    [
                        r["task"],
                        r["seed"],
                        key,
                        m["precision"],
                        m["recall"],
                        m["f1"],
                        m["false_positive_rate"],
                        m["onset_delay_median_ms"],
                        r["threshold"],
                        r["force_rmse_N"],
                    ]
                )
    try:
        os.environ.setdefault("MPLCONFIGDIR", str(out / "mplconfig"))
        localdeps = Path(__file__).resolve().parents[2] / "tmp/pdf_math_deps"
        if localdeps.exists():
            sys.path.append(str(localdeps))
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        for task, seed, data, wrench, scores, pred, truth_any, truth_net, threshold in plot_inputs:
            t = data["time"] - data["time"][0] + 0.002
            fig, ax = plt.subplots(3, 1, figsize=(11, 7), sharex=True, constrained_layout=True)
            ax[0].plot(
                t,
                np.linalg.norm(data["truth_wrench"][:, :3], axis=1),
                label="True net EEF force",
                lw=1,
                color="black",
            )
            ax[0].plot(
                t,
                np.linalg.norm(wrench[:, :3], axis=1),
                label="Estimated equivalent force",
                lw=0.8,
                alpha=0.8,
            )
            ax[0].set_ylabel("Force norm [N]")
            ax[0].legend(loc="upper left")
            ax[0].set_title(f"{task} / pilot evaluation seed {seed}")
            ax[1].plot(t, scores, label="Filtered force-equivalent score")
            ax[1].axhline(threshold, ls="--", color="red", label="Contact ON threshold")
            ax[1].axhline(threshold * 0.6, ls=":", color="orange", label="Contact OFF threshold")
            ax[1].set_ylabel("Score [N-eq]")
            ax[1].legend(loc="upper left")
            ax[2].step(
                t, truth_any.astype(float) + 2.4, label="True any local contact", where="post"
            )
            ax[2].step(t, truth_net.astype(float) + 1.2, label="True net load", where="post")
            ax[2].step(t, pred.astype(float), label="Detected", where="post")
            ax[2].set_yticks([])
            ax[2].set_xlabel("Simulation time [s]")
            ax[2].legend(loc="upper left")
            for a in ax:
                a.grid(alpha=0.2)
            fig.savefig(out / f"{task}_seed{seed}.png", dpi=160)
            fig.savefig(out / f"{task}_seed{seed}.pdf")
            plt.close(fig)
    except ImportError as error:
        print("Plot dependencies unavailable:", error)
    print(json.dumps({k: v for k, v in result.items() if k != "episodes"}, indent=2))
    for r in summaries:
        print(
            r["task"],
            r["seed"],
            json.dumps(
                {
                    k: r[k]
                    for k in [
                        "threshold",
                        "any_eef_contact",
                        "net_eef_load",
                        "force_rmse_N",
                        "residual_torque_rmse_Nm",
                        "estimator_ms_p50_p95",
                        "other_arm_contact_ticks",
                        "cancellation_contact_ticks",
                    ]
                }
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    main(p.parse_args().root)
