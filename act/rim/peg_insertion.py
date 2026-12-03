# =============================================================================
# Module: robust_scheduling.peg_insertion
# Purpose: Measure paired fixed-path insertion under different command durations
# =============================================================================
import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(os.environ.get("RIM_ROOT", "rim_v6")).resolve()
BASE = ROOT / "cache/projects/2026_gr00t_droid/robust_scheduling"
DT = 0.002
FACTORS = (2.0, 1.0, 0.75, 0.5, 0.375, 0.25, 0.125)


def save(path, value):
    """
    Save readable experiment metadata.

    Parameters:
        path: Destination JSON path.
        value: JSON-compatible object.
    Returns:
        None; writes the destination.
    """
    path.write_text(json.dumps(value, indent=2) + "\n")


def protocol():
    """
    Define the scene population and evaluation before running the speed sweep.

    Parameters:
        None.
    Returns:
        Fixed geometry, paired scenes, speeds and geometric success definition.
    """
    scenes = []
    # Both signs and axes are retained, including the harder offset-angle combinations.
    for level, offset in enumerate((0.0, 0.00075, 0.0015, 0.00225)):
        for variant in range(6):
            phi = variant * np.pi / 3
            angle = (0.0, 0.75, 1.5)[variant % 3]
            scenes.append(
                dict(
                    id=len(scenes),
                    offset_x=float(offset * np.cos(phi)),
                    offset_y=float(offset * np.sin(phi)),
                    tilt_x_deg=float(angle * np.cos(phi)),
                    tilt_y_deg=float(angle * np.sin(phi)),
                    friction=(0.3, 0.6, 0.9)[variant % 3],
                )
            )
    return dict(
        version=1,
        task="square_peg_insertion",
        dt=DT,
        reference_hz=15,
        path_seconds=3.0,
        path_distance_m=0.085,
        hold_seconds=0.5,
        extra_probe_seconds=2.0,
        peg_width_m=0.016,
        peg_length_m=0.06,
        hole_width_m=0.018,
        hole_depth_m=0.05,
        chamfer_height_m=0.003,
        chamfer_top_width_m=0.024,
        compliance=dict(
            lateral_stiffness_N_m=300.0,
            lateral_damping_Ns_m=1.5,
            angular_stiffness_Nm_rad=0.8,
            angular_damping_Nms_rad=0.02,
        ),
        success=dict(
            depth_m=0.028,
            lateral_m=0.0015,
            tilt_deg=2.5,
            tip_speed_m_s=0.005,
            continuous_seconds=0.1,
        ),
        duration_factors=list(FACTORS),
        scenes=scenes,
        scope="Mounted compliant tool; scripted frozen joint references; no learned policy or force constraint.",
        evaluation="Success uses depth, alignment and physical rest, never a force threshold. All 24 scenes retained.",
    )


def make_scene(out, scene):
    """
    Build a chamfered open hole and a passively compliant hand-mounted square peg.

    Parameters:
        out: Generated XML destination.
        scene: Fixed fixture offset, tilt and friction configuration.
    Returns:
        XML destination; writes only generated cache assets.
    """
    source = ROOT / "cache/projects/2026_gr00t_droid/scene.xml"
    tree = ET.parse(source)
    root = tree.getroot()
    compiler = root.find("compiler")
    compiler.set("meshdir", str((source.parent / compiler.get("meshdir")).resolve()))
    world, asset = root.find("worldbody"), root.find("asset")
    # Preserve the native robot, actuators, integrator and table while replacing only task objects.
    for body in list(world.findall("body")):
        if body.get("name") in ("blue_block", "green_tray"):
            world.remove(body)
    hand = root.find(".//body[@name='hand']")
    peg = ET.SubElement(hand, "body", name="insertion_tool", pos="0 0 .12")
    for name, axis in (("x", "1 0 0"), ("y", "0 1 0")):
        ET.SubElement(
            peg,
            "joint",
            name="tool_slide_" + name,
            type="slide",
            axis=axis,
            range="-.006 .006",
            stiffness="300",
            damping="1.5",
            armature=".0001",
            springref="0",
            frictionloss="0",
            limited="true",
        )
    for name, axis in (("x", "1 0 0"), ("y", "0 1 0")):
        ET.SubElement(
            peg,
            "joint",
            name="tool_hinge_" + name,
            type="hinge",
            axis=axis,
            range="-.12 .12",
            stiffness=".8",
            damping=".02",
            armature=".00001",
            springref="0",
            frictionloss="0",
            limited="true",
        )
    # Explicit collision masks separate the attached tool from the fingers without removing fixture contact.
    ET.SubElement(
        peg,
        "geom",
        name="insertion_peg",
        type="box",
        pos="0 0 .03",
        size=".008 .008 .03",
        mass=".08",
        rgba=".95 .55 .1 1",
        contype="4",
        conaffinity="4",
        condim="3",
        friction="%g .005 .0001" % scene["friction"],
        solref="%g 1" % scene.get("contact_time_constant", 0.01),
        solimp=".95 .99 .001",
    )
    ET.SubElement(peg, "site", name="peg_tip", pos="0 0 .06", size=".002", rgba="1 0 0 1")
    rotation = Rotation.from_euler("xy", [scene["tilt_x_deg"], scene["tilt_y_deg"]], degrees=True)
    quat = rotation.as_quat()[[3, 0, 1, 2]]
    fixture = ET.SubElement(
        world,
        "body",
        name="insertion_fixture",
        pos="%g %g .14" % (0.5 + scene["offset_x"], scene["offset_y"]),
        quat=" ".join(map(str, quat)),
    )
    # Four convex wedges form an actual opening; each inner face is vertical below its chamfer.
    cross = ((0.009, -0.05), (0.05, -0.05), (0.05, 0.0), (0.012, 0.0), (0.009, -0.003))
    vertices = [(x, y, z) for y in (-0.05, 0.05) for x, z in cross]
    ET.SubElement(
        asset,
        "mesh",
        name="insertion_wall_mesh",
        vertex=" ".join(str(v) for xyz in vertices for v in xyz),
    )
    for wall in range(4):
        ET.SubElement(
            fixture,
            "geom",
            name="insertion_wall_%d" % wall,
            type="mesh",
            mesh="insertion_wall_mesh",
            euler="0 0 %g" % (wall * np.pi / 2),
            rgba=".2 .5 .8 .8",
            contype="5",
            conaffinity="5",
            condim="3",
            friction="%g .005 .0001" % scene["friction"],
            solref="%g 1" % scene.get("contact_time_constant", 0.01),
            solimp=".95 .99 .001",
        )
    ET.SubElement(
        world,
        "camera",
        name="insertion_close",
        pos=".79 -.34 .36",
        xyaxes=".76 .65 0 -.25 .29 .92",
        fovy="42",
    )
    tree.write(out, encoding="unicode")
    return out


def indexes(model):
    """
    Resolve robot arm and mounted-tool ownership without index assumptions.

    Parameters:
        model: Compiled task model.
    Returns:
        Arm state/control indices and task body/site indices.
    """
    arm = np.array([model.joint("joint%d" % i).qposadr[0] for i in range(1, 8)])
    dofs = np.array([model.joint("joint%d" % i).dofadr[0] for i in range(1, 8)])
    return dict(
        arm=arm,
        dofs=dofs,
        hand=model.body("hand").id,
        tool=model.body("insertion_tool").id,
        fixture=model.body("insertion_fixture").id,
        peg=model.geom("insertion_peg").id,
        tip=model.site("peg_tip").id,
    )


def make_path(xml, out):
    """
    Freeze a single straight Cartesian insertion path using installed RIM BodyIK.

    Parameters:
        xml: Nominal scene used only for kinematic path generation.
        out: Generated path NPZ destination.
    Returns:
        Path validation metadata; writes initial target and 45 fixed joint commands.
    Raises:
        RuntimeError: An IK target misses its positional or orientation tolerance.
    """
    from rim_v6.mujoco_sim import MuJoCoParser, BodyIK
    from rim_v6.kinematics import pr2t

    env = MuJoCoParser(rel_xml_path=str(xml), verbose=False)
    info = indexes(env.model)
    env.data.qpos[info["arm"]] = [0, -np.pi / 5, 0, -4 * np.pi / 5, 0, 3 * np.pi / 5, 0]
    env.forward()
    ik = BodyIK(env=env, joints_use=["joint%d" % i for i in range(1, 8)], max_ik_tick=250)
    rotation = np.diag([1.0, -1.0, -1.0])
    targets, errors = [], []
    # Equal command spacing isolates timing; the path is never regenerated from accelerated robot states.
    for fraction in np.linspace(0.0, 1.0, 46):
        desired = np.array([0.5, 0.0, 0.37 - 0.085 * fraction])
        ik.clear_targets()
        body = env.data.body("hand")
        ik.add_frame_target(
            T_curr=pr2t(body.xpos, body.xmat.reshape(3, 3)),
            T_trgt=pr2t(desired, rotation),
            body_name="hand",
        )
        result = ik.solve_ik(env=env, nullspace_control_flag=False)
        env.data.qpos[:] = result["qpos_full_best"]
        env.forward()
        position_error = float(np.linalg.norm(env.data.body("hand").xpos - desired))
        rotation_error = float(np.linalg.norm(env.data.body("hand").xmat.reshape(3, 3) - rotation))
        if position_error > 2e-5 or rotation_error > 2e-4:
            raise RuntimeError("IK tolerance: %s" % ((position_error, rotation_error),))
        targets.append(env.data.qpos[info["arm"]].copy())
        errors.append([position_error, rotation_error])
    # No state-dependent clipping, interpolation or feedback changes these stored references during replay.
    targets = np.array(targets)
    np.savez_compressed(out, initial=targets[0], commands=targets[1:], errors=errors)
    return dict(
        targets=len(targets) - 1,
        max_position_error_m=float(np.max(np.array(errors)[:, 0])),
        command_sha256=hashlib.sha256(targets[1:].tobytes()).hexdigest(),
    )


def ticks_for(factor, count=45):
    """
    Quantize uniform timing while retaining every target at least one physics step.

    Parameters:
        factor: Duration relative to the 3 second native schedule.
        count: Number of unchanged references.
    Returns:
        Positive integer durations with the exact rounded total.
    Raises:
        ValueError: Requested total cannot execute every reference.
    """
    total = int(round(count / 15 / DT * factor))
    if total < count:
        raise ValueError("Duration too short for positive command holds")
    return np.diff(np.rint(np.linspace(0, total, count + 1)).astype(int))


def measurements(model, data, info):
    """
    Measure tool-wall contact loads and insertion geometry in the fixture frame.

    Parameters:
        model: Native compiled model.
        data: Current forwarded state.
        info: Resolved indices.
    Returns:
        Tip geometry, net world force, moment, gross normal load and arm contact torques.
    """
    origin = data.xpos[info["fixture"]]
    rotation = data.xmat[info["fixture"]].reshape(3, 3)
    tip = data.site_xpos[info["tip"]]
    local = rotation.T @ (tip - origin)
    jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, jp, jr, info["tip"])
    speed = float(np.linalg.norm(jp @ data.qvel))
    axis = data.xmat[info["tool"]].reshape(3, 3)[:, 2]
    tilt = float(np.rad2deg(np.arccos(np.clip(-axis @ rotation[:, 2], -1, 1))))
    net, moment, tau, load = np.zeros(3), np.zeros(3), np.zeros(model.nv), np.zeros(6)
    gross = normal = max_normal = penetration = 0.0
    active = 0
    # Contact-point summation retains opposing wall forces that cancel in the net resultant.
    for number, contact in enumerate(data.contact):
        if contact.efc_address < 0 or info["peg"] not in (contact.geom1, contact.geom2):
            continue
        mujoco.mj_contactForce(model, data, number, load)
        sign = -1.0 if contact.geom1 == info["peg"] else 1.0
        frame = contact.frame.reshape(3, 3).T
        force, torque = sign * (frame @ load[:3]), sign * (frame @ load[3:])
        net += force
        moment += torque + np.cross(contact.pos - tip, force)
        mujoco.mj_applyFT(model, data, force, torque, contact.pos, info["tool"], tau)
        gross += np.linalg.norm(force)
        normal += abs(load[0])
        max_normal = max(max_normal, abs(load[0]))
        penetration = max(penetration, -contact.dist)
        active += 1
    # The independent Jacobian projection must match the sum of each contact-point torque.
    mapped = jp[:, info["dofs"]].T @ net + jr[:, info["dofs"]].T @ moment
    error = float(np.max(np.abs(mapped - tau[info["dofs"]])))
    return np.r_[
        -local[2],
        np.linalg.norm(local[:2]),
        tilt,
        speed,
        net,
        moment,
        gross,
        normal,
        max_normal,
        active,
        penetration,
        tau[info["dofs"]],
        error,
    ]


def success_samples(values, spec):
    """
    Apply force-independent physical insertion and stability thresholds.

    Parameters:
        values: Rows of measured depth, lateral offset, tilt and speed.
        spec: Frozen success thresholds.
    Returns:
        Boolean geometric/rest predicate for each sample.
    """
    return (
        (values[:, 0] >= spec["depth_m"])
        & (values[:, 1] <= spec["lateral_m"])
        & (values[:, 2] <= spec["tilt_deg"])
        & (values[:, 3] <= spec["tip_speed_m_s"])
    )


def stable_at(good, endpoint, window=50):
    """
    Require both endpoints of every interval in the trailing stability window.

    Parameters:
        good: Sample-wise success predicate.
        endpoint: Last sample included in the evaluation.
        window: Required elapsed physics intervals.
    Returns:
        Whether success persists for the entire trailing window.
    """
    return bool(endpoint >= window and np.all(good[endpoint - window : endpoint + 1]))


def run_trial(job):
    """
    Replay one paired scene and timing condition from the same settled initial state.

    Parameters:
        job: Experiment directory, scene configuration and duration factor.
    Returns:
        Trial summary; writes complete states, controls and force traces.
    Raises:
        RuntimeError: The physical simulation reports numerical instability.
    """
    folder, scene, factor = job
    folder = Path(folder)
    spec = json.loads((folder / "protocol.json").read_text())
    name = "scene%02d_factor%g" % (scene["id"], factor)
    out = folder / name
    out.mkdir(exist_ok=False)
    xml = make_scene(out / "scene.xml", scene)
    model = mujoco.MjModel.from_xml_path(str(xml))
    dt = float(spec.get("simulation_dt", DT))
    model.opt.timestep = dt
    subdivision = int(round(DT / dt))
    assert abs(subdivision * dt - DT) < 1e-12
    data, info = mujoco.MjData(model), indexes(model)
    path = np.load(folder / "frozen_path.npz")
    data.qpos[info["arm"]] = path["initial"]
    for finger in ("finger_joint1", "finger_joint2"):
        data.qpos[model.joint(finger).qposadr[0]] = 0.04
    data.ctrl[:] = np.r_[path["initial"], 255.0]
    mujoco.mj_forward(model, data)
    # The fixed preparation occurs before the timed insertion and is identical across paired speeds.
    mujoco.mj_step(model, data, nstep=int(round(2.0 / dt)))
    mujoco.mj_forward(model, data)
    initial = np.r_[data.qpos, data.qvel, data.act, data.ctrl, data.qacc_warmstart]
    initial_measure = measurements(model, data, info)
    if initial_measure[13] != 0:
        raise RuntimeError("Unexpected initial tool contact")
    durations = ticks_for(factor, len(path["commands"])) * subdivision
    controls = np.repeat(np.c_[path["commands"], np.full(len(durations), 255.0)], durations, axis=0)
    prefix, probe = len(controls), int(round(spec["extra_probe_seconds"] / dt))
    states, values, velocities, actual_control = [], [], [], []
    # Record pre-step forward dynamics at every2ms sample, including every terminal endpoint.
    for tick in range(prefix + probe + 1):
        data.ctrl[:] = controls[min(tick, prefix - 1)]
        mujoco.mj_forward(model, data)
        values.append(measurements(model, data, info))
        states.append(data.qpos.copy())
        velocities.append(data.qvel.copy())
        actual_control.append(data.ctrl.copy())
        if tick < prefix + probe:
            mujoco.mj_step(model, data)
        if any(w.number for w in data.warning) or not np.isfinite(data.qpos).all():
            raise RuntimeError("MuJoCo numerical warning or non-finite state")
    values = np.array(values)
    if values[:, -1].max() > 1e-8:
        raise RuntimeError("Contact torque / Jacobian wrench mismatch")
    good = success_samples(values, spec["success"])
    endpoints = {str(t): prefix + int(round(t / dt)) for t in (0.0, 0.1, 0.5, 1.0, 2.0)}
    endpoint = endpoints["0.5"]
    force = np.linalg.norm(values[: endpoint + 1, 4:7], axis=1)
    moments = np.linalg.norm(values[: endpoint + 1, 7:10], axis=1)
    # Primary peak and impulse stop at the same500ms hold; longer probes are secondary diagnostics only.
    result = dict(
        scene=scene,
        factor=factor,
        prefix_seconds=prefix * dt,
        total_seconds=endpoint * dt,
        simulation_dt=dt,
        success=stable_at(good, endpoint, int(round(0.1 / dt))),
        endpoint_success=bool(good[endpoint]),
        success_by_hold={k: stable_at(good, v, int(round(0.1 / dt))) for k, v in endpoints.items()},
        force_peak_N=float(force.max()),
        force_p95_N=float(np.quantile(force, 0.95)),
        moment_peak_Nm=float(moments.max()),
        normal_sum_peak_N=float(values[: endpoint + 1, 11].max()),
        individual_normal_peak_N=float(values[: endpoint + 1, 12].max()),
        force_norm_impulse_Ns=float(np.trapezoid(force, dx=dt)),
        normal_impulse_Ns=float(np.trapezoid(values[: endpoint + 1, 11], dx=dt)),
        penetration_peak_m=float(values[: endpoint + 1, 14].max()),
        final_depth_m=float(values[endpoint, 0]),
        final_lateral_m=float(values[endpoint, 1]),
        final_tilt_deg=float(values[endpoint, 2]),
        final_speed_m_s=float(values[endpoint, 3]),
        initial_sha256=hashlib.sha256(initial.tobytes()).hexdigest(),
        command_sha256=hashlib.sha256(path["commands"].tobytes()).hexdigest(),
        jacobian_error_max=float(values[:, -1].max()),
        numerical_warnings=[int(w.number) for w in data.warning],
    )
    np.savez_compressed(
        out / "physical.npz",
        q=states,
        v=velocities,
        control=actual_control,
        measure=values,
        good=good,
        initial=initial,
        durations=durations,
        prefix=prefix,
        time=np.arange(len(values)) * dt,
    )
    save(out / "result.json", result)
    return result


def validate_assets(xml, path_file):
    """
    Check the real aperture, side-wall collision and unchanged native controller.

    Parameters:
        xml: Aligned task scene.
        path_file: Frozen reference path.
    Returns:
        Geometry and actuator parity diagnostics.
    Raises:
        RuntimeError: A physical or controller invariant fails.
    """
    model = mujoco.MjModel.from_xml_path(str(xml))
    baseline = mujoco.MjModel.from_xml_path(str(ROOT / "cache/projects/2026_gr00t_droid/scene.xml"))
    data, info = mujoco.MjData(model), indexes(model)
    data.qpos[info["arm"]] = np.load(path_file)["commands"][-1]
    mujoco.mj_forward(model, data)
    aligned = measurements(model, data, info)
    # A centered peg must occupy the real hole without wall contact at the final target depth.
    if abs(aligned[0] - 0.035) > 1e-5 or aligned[13] != 0:
        raise RuntimeError("The aperture is not open at its nominal inserted pose")
    data.qpos[model.joint("tool_slide_x").qposadr[0]] = 0.003
    mujoco.mj_forward(model, data)
    displaced = measurements(model, data, info)
    if displaced[13] == 0:
        raise RuntimeError("The side wall is not collidable")
    # The mounted passive tool must not introduce active actuators or alter native arm gains/limits.
    for name in (
        "actuator_gainprm",
        "actuator_biasprm",
        "actuator_forcerange",
        "actuator_ctrlrange",
    ):
        if not np.array_equal(getattr(model, name), getattr(baseline, name)):
            raise RuntimeError("Native actuator changed: " + name)
    if model.opt.timestep != DT or model.opt.integrator != baseline.opt.integrator or model.nu != 8:
        raise RuntimeError("Native timing, integrator or actuator count changed")
    return dict(
        aperture_clear=True,
        aligned_depth_m=float(aligned[0]),
        displaced_contact_points=int(displaced[13]),
        actuator_parameters_equal=True,
        native_dt_seconds=model.opt.timestep,
        passive_tool_dofs=4,
    )


def main():
    """
    Prepare the fixed protocol/path or execute all requested paired trials.

    Parameters:
        None; parses command-line configuration.
    Returns:
        None; creates generated experiment artifacts and progress output.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="peg_insertion_speed1")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    folder = BASE / args.out
    folder.mkdir(exist_ok=True, parents=True)
    if args.prepare:
        spec = protocol()
        save(folder / "protocol.json", spec)
        xml = make_scene(folder / "nominal_scene.xml", spec["scenes"][0])
        save(folder / "path_validation.json", make_path(xml, folder / "frozen_path.npz"))
        save(folder / "asset_validation.json", validate_assets(xml, folder / "frozen_path.npz"))
        print((folder / "path_validation.json").read_text(), flush=True)
        return
    # Smoke runs use a separate folder with the same prepared protocol to avoid contaminating the final population.
    spec = json.loads((folder / "protocol.json").read_text())
    scenes = spec["scenes"][:1] if args.smoke else spec["scenes"]
    factors = (1.0, 0.25) if args.smoke else spec["duration_factors"]
    jobs = [(str(folder), scene, factor) for scene in scenes for factor in factors]
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(run_trial, jobs):
            results.append(result)
            print(json.dumps(result), flush=True)
    # Paired initial state and target hashes must match across every duration condition.
    for scene in scenes:
        rows = [r for r in results if r["scene"]["id"] == scene["id"]]
        assert len({r["initial_sha256"] for r in rows}) == 1
        assert len({r["command_sha256"] for r in rows}) == 1
    save(folder / "results.json", results)


if __name__ == "__main__":
    main()
