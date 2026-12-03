# =============================================================================
# Module: robust_scheduling.grasped_peg_sensitivity
# Purpose: Test insertion outcomes at finer physics steps without changing command timing
# =============================================================================
import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import mujoco
import numpy as np
from grasped_peg import BASE, DT, indices, measure, gates, stable_at, save


def run(job):
    """
    Subdivide physics intervals while holding each original command for the same elapsed time.

    Parameters:
        job: Primary source, output folder, scene ID, duration factor and physics timestep.
    Returns:
        Paired force and physical success metrics; saves all fine-step measurements.
    Raises:
        RuntimeError: A numerical warning or external applied force invalidates the replay.
    """
    source, out, scene, factor, dt = job
    source, out = Path(source), Path(out)
    model = mujoco.MjModel.from_xml_path(str(source / ("scene%02d" % scene) / "scene.xml"))
    model.opt.timestep = dt
    data, idx = mujoco.MjData(model), indices(model)
    state = np.load(source / ("scene%02d" % scene) / "preparation.npz")["state"]
    mujoco.mj_setState(model, data, state, mujoco.mjtState.mjSTATE_INTEGRATION)
    original = np.load(source / ("scene%02d_factor%g" % (scene, factor)) / "physical.npz")
    if not 0 < dt <= DT:
        raise ValueError("The physics step must be positive and at most one control interval")
    subdivision = int(round(DT / dt))
    if abs(subdivision * dt - DT) >= 1e-12:
        raise ValueError("The physics step must divide the control interval evenly")
    prefix = int(original["prefix"]) * subdivision
    count = (len(original["control"]) - 1) * subdivision
    values = []
    video_q = []
    # These runs preserve the native 500 Hz reference stream, not a newly sampled path or fresh preparation.
    for tick in range(count + 1):
        data.ctrl[:] = original["control"][tick // subdivision]
        mujoco.mj_forward(model, data)
        values.append(measure(model, data, idx))
        if scene in (0, 21) and tick % subdivision == 0:
            video_q.append(data.qpos.copy())
        if (
            np.any(data.qfrc_applied)
            or np.any(data.xfrc_applied)
            or any(w.number for w in data.warning)
        ):
            raise RuntimeError("Invalid physical replay")
        if tick < count:
            mujoco.mj_step(model, data)
    values = np.array(values)
    geometry, grasped, settled = gates(values)
    endpoint = prefix + int(round(0.5 / dt))
    window = int(round(0.1 / dt))
    result = dict(
        scene=scene,
        factor=factor,
        dt=dt,
        prefix_seconds=prefix * dt,
        total_seconds=endpoint * dt,
        geometry_success=stable_at(geometry, endpoint, window),
        grasped_success=stable_at(grasped, endpoint, window),
        settled_success=stable_at(settled, endpoint, window),
        force_peak_N=float(np.linalg.norm(values[: endpoint + 1, 6:9], axis=1).max()),
        normal_sum_peak_N=float(values[: endpoint + 1, 12].max()),
        penetration_peak_m=float(values[: endpoint + 1, 13].max()),
        final_measure=values[endpoint].tolist(),
        state_sha256=hashlib.sha256(state.tobytes()).hexdigest(),
        original_control_sha256=hashlib.sha256(original["control"].tobytes()).hexdigest(),
        warnings=[int(w.number) for w in data.warning],
        success_by_hold={
            str(t): dict(
                geometry=stable_at(geometry, prefix + int(round(t / dt)), window),
                grasped=stable_at(grasped, prefix + int(round(t / dt)), window),
                settled=stable_at(settled, prefix + int(round(t / dt)), window),
            )
            for t in (0.5, 1.0, 2.0)
        },
    )
    name = "scene%02d_factor%g" % (scene, factor)
    np.savez_compressed(
        out / (name + ".npz"),
        measure=values,
        time=np.arange(count + 1) * dt,
        prefix=prefix,
        video_q=np.array(video_q),
    )
    save(out / (name + ".json"), result)
    return result


def main():
    """
    Run all 24 paired scenes at three fixed speeds for an explicitly finer timestep.

    Parameters:
        None; reads output name and timestep arguments.
    Returns:
        None; saves complete 72-run sensitivity results.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source", type=Path, help="Directory with prepared scenes and native 500 Hz controls"
    )
    parser.add_argument("--out", type=Path, default=Path("grasped_peg_finest1"))
    parser.add_argument("--dt", type=float, default=0.00025)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    source = args.source or BASE / "grasped_peg_speed1"
    out = BASE / args.out
    out.mkdir(parents=True, exist_ok=False)
    jobs = [
        (str(source), str(out), scene, factor, args.dt)
        for scene in range(24)
        for factor in (1.0, 0.25, 0.125)
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(run, jobs))
    save(out / "results.json", rows)
    print("Completed %d exact-input sensitivity runs" % len(rows), flush=True)


if __name__ == "__main__":
    main()
