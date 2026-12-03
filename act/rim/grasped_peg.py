# =============================================================================
# Module: robust_scheduling.grasped_peg
# Purpose: Compare frozen insertion timing with a physically grasped free-body peg
# =============================================================================
import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco
import numpy as np
from scipy.interpolate import CubicSpline
from peg_insertion import ROOT, BASE, DT, save, ticks_for, stable_at, make_scene as mounted_scene


def protocol():
    """
    Declare the physical grasp task and paired evaluation before running comparisons.

    Parameters:
        None.
    Returns:
        Geometry, task gates and24 fixed fixture scenes.
    """
    scenes = []
    for offset in (0.0, 0.0005, 0.001, 0.0015):
        for variant in range(6):
            phi = variant * np.pi / 3
            angle = (0.0, 0.5, 1.0)[variant % 3]
            scenes.append(
                dict(
                    id=len(scenes),
                    offset_x=float(offset * np.cos(phi)),
                    offset_y=float(offset * np.sin(phi)),
                    tilt_x_deg=float(angle * np.cos(phi)),
                    tilt_y_deg=float(angle * np.sin(phi)),
                    friction=(0.2, 0.4, 0.6)[variant % 3],
                    contact_time_constant=0.004,
                )
            )
    return dict(
        version=1,
        dt=DT,
        duration_factors=[2.0, 1.0, 0.75, 0.5, 0.375, 0.25, 0.125],
        scenes=scenes,
        peg=dict(
            width_m=0.016,
            head_width_m=0.028,
            head_length_m=0.02,
            length_m=0.09,
            mass_kg=0.03,
            grasp_friction=0.8,
        ),
        fixture=dict(center=[0.5, 0.04, 0.14], width_m=0.018, chamfer_m=0.003, depth_m=0.05),
        success=dict(
            depth_m=0.025,
            lateral_m=0.0015,
            tilt_deg=3.0,
            tip_speed_m_s=0.005,
            bilateral_contact_N=0.001,
            continuous_seconds=0.1,
        ),
        primary_hold_seconds=0.5,
        probe_hold_seconds=2.0,
        reference_mode="One fixed cubic joint-reference path sampled at native500Hz; uniform phase-time scaling only.",
        scope="Free-body30g peg held by native fingers through friction; no weld, spring mount, suction or applied force.",
        timing="Compare insertion only after identical physical approach, closure, lift, transfer and settling.",
    )


def make_scene(path, scene):
    """
    Replace the obsolete mounted tool with a free peg and supported physical fixtures.

    Parameters:
        path: Generated MJCF destination.
        scene: Declared fixture errors and wall friction.
    Returns:
        XML destination with native robot and actuator definitions unchanged.
    """
    mounted_scene(path, scene)
    tree = ET.parse(path)
    root = tree.getroot()
    world = root.find("worldbody")
    hand = root.find(".//body[@name='hand']")
    hand.remove(hand.find("body[@name='insertion_tool']"))
    fixture = world.find("body[@name='insertion_fixture']")
    fixture.set("pos", "%g %g .14" % (0.5 + scene["offset_x"], 0.04 + scene["offset_y"]))
    # A visible solid pedestal supports the hole, leaving50mm available insertion depth above its floor.
    ET.SubElement(
        world,
        "geom",
        name="fixture_pedestal",
        type="box",
        pos=".5 .04 .045",
        size=".05 .05 .045",
        rgba=".18 .23 .28 1",
        contype="1",
        conaffinity="1",
    )
    ET.SubElement(
        world,
        "geom",
        name="pickup_pedestal",
        type="box",
        pos=".45 -.12 .01",
        size=".045 .045 .01",
        rgba=".35 .38 .42 1",
        contype="1",
        conaffinity="1",
    )
    peg = ET.SubElement(world, "body", name="grasped_peg", pos=".45 -.12 .065")
    ET.SubElement(peg, "freejoint", name="peg_free")
    ET.SubElement(
        peg,
        "geom",
        name="free_peg_geom",
        type="box",
        size=".008 .008 .045",
        mass=".02",
        rgba=".95 .55 .1 1",
        friction=".8 .005 .0001",
        condim="3",
        contype="1",
        conaffinity="1",
        solref=".004 1",
        solimp=".95 .99 .001",
    )
    ET.SubElement(
        peg,
        "geom",
        name="peg_grip_head",
        type="box",
        pos="0 0 .035",
        size=".014 .014 .01",
        mass=".01",
        rgba=".9 .43 .05 1",
        friction=".8 .005 .0001",
        condim="3",
        contype="1",
        conaffinity="1",
        solref=".004 1",
        solimp=".95 .99 .001",
    )
    ET.SubElement(peg, "site", name="free_peg_tip", pos="0 0 -.045", size=".001", rgba="1 0 0 1")
    # Explicit wall pairs vary hole friction without changing the finger/peg grip material.
    contact = root.find("contact")
    if contact is None:
        contact = ET.SubElement(root, "contact")
    for wall in range(4):
        geom = root.find(".//geom[@name='insertion_wall_%d']" % wall)
        geom.set("rgba", ".18 .5 .7 1")
        ET.SubElement(
            contact,
            "pair",
            geom1="free_peg_geom",
            geom2="insertion_wall_%d" % wall,
            condim="3",
            friction="%g %g .005 .0001 .0001" % (scene["friction"], scene["friction"]),
            solref=".004 1",
            solimp=".95 .99 .001",
        )
    tree.write(path, encoding="unicode")
    return path


def indices(model):
    """
    Resolve physical object, hand, finger and arm indices.

    Parameters:
        model: Compiled free-peg model.
    Returns:
        Named model indices used by preparation, scoring and force accounting.
    """
    return dict(
        arm=np.array([model.joint("joint%d" % i).qposadr[0] for i in range(1, 8)]),
        dofs=np.array([model.joint("joint%d" % i).dofadr[0] for i in range(1, 8)]),
        hand=model.body("hand").id,
        peg=model.body("grasped_peg").id,
        fixture=model.body("insertion_fixture").id,
        tip=model.site("free_peg_tip").id,
        left=model.body("left_finger").id,
        right=model.body("right_finger").id,
        peg_geom=model.geom("free_peg_geom").id,
        peg_geoms={model.geom("free_peg_geom").id, model.geom("peg_grip_head").id},
        walls={model.geom("insertion_wall_%d" % i).id for i in range(4)},
    )


def create_path(xml, destination):
    """
    Generate physical pickup and insertion references using installed RIM BodyIK once.

    Parameters:
        xml: Nominal free-peg scene.
        destination: Frozen path NPZ destination.
    Returns:
        IK accuracy and path hashes; writes immutable control targets and phase labels.
    Raises:
        RuntimeError: The kinematic path cannot achieve the declared accuracy.
    """
    from rim_v6.mujoco_sim import MuJoCoParser, BodyIK
    from rim_v6.kinematics import pr2t

    env = MuJoCoParser(rel_xml_path=str(xml), verbose=False)
    idx = indices(env.model)
    env.data.qpos[idx["arm"]] = [0, -np.pi / 5, 0, -4 * np.pi / 5, 0, 3 * np.pi / 5, 0]
    env.forward()
    ik = BodyIK(env=env, joints_use=["joint%d" % i for i in range(1, 8)], max_ik_tick=200)
    poses = [np.array([0.45, -0.12, 0.26])]
    controls = [255.0]
    phases = ["start"]
    # Closed fingers lift from the pickup pedestal before moving laterally to the independently supported fixture.
    segments = [
        ("approach", [0.45, -0.12, 0.2034], 1.0, 255.0),
        ("close", [0.45, -0.12, 0.2034], 1.0, 0.0),
        ("lift", [0.45, -0.12, 0.38], 2.0, 0.0),
        ("transfer", [0.5, 0.04, 0.38], 2.0, 0.0),
        ("settle", [0.5, 0.04, 0.38], 0.6, 0.0),
        ("insert", [0.5, 0.04, 0.2884], 3.0, 0.0),
    ]
    for phase, target, seconds, gripper in segments:
        start = poses[-1].copy()
        for f in np.linspace(0.0, 1.0, int(round(seconds * 15)) + 1)[1:]:
            blend = 10 * f**3 - 15 * f**4 + 6 * f**5
            poses.append(start + (np.array(target) - start) * blend)
            controls.append(gripper)
            phases.append(phase)
    # The peg state is not used for IK feedback or attached to the robot while generating these references.
    q, references, errors = [], [], []
    rotation = np.diag([1.0, -1.0, -1.0])
    for position in poses:
        ik.clear_targets()
        body = env.data.body("hand")
        ik.add_frame_target(
            T_curr=pr2t(body.xpos, body.xmat.reshape(3, 3)),
            T_trgt=pr2t(position, rotation),
            body_name="hand",
        )
        result = ik.solve_ik(env=env, nullspace_control_flag=False)
        env.data.qpos[:] = result["qpos_full_best"]
        env.forward()
        error = float(np.linalg.norm(env.data.body("hand").xpos - position))
        if error > 2e-5:
            raise RuntimeError("IK target not reached: %g" % error)
        q.append(env.data.qpos[idx["arm"]].copy())
        # Native affine actuators have no gravity feedforward; encode static compensation in frozen references.
        compensation = env.data.qfrc_bias[idx["dofs"]].copy()
        references.append(q[-1] + compensation / env.model.actuator_gainprm[:7, 0])
        errors.append(error)
    q = np.array(q)
    phase = np.array(phases)
    actual = np.c_[references, controls]
    np.savez_compressed(
        destination,
        initial=actual[0],
        initial_q=q[0],
        preparation=actual[(phase != "insert") & (phase != "start")],
        preparation_phase=phase[(phase != "insert") & (phase != "start")],
        insertion=actual[phase == "insert"],
    )
    return dict(
        max_ik_position_error_m=max(errors),
        insert_commands=int(np.sum(phase == "insert")),
        insertion_sha256=hashlib.sha256(actual[phase == "insert"].tobytes()).hexdigest(),
    )


def measure(model, data, idx):
    """
    Separate finger gripping loads from peg-wall loads and measure free-object insertion.

    Parameters:
        model: Native task model.
        data: Forwarded dynamic state.
        idx: Resolved ownership indices.
    Returns:
        Geometry, fingertip loads, fixture wrench, slip pose and contact diagnostics.
    """
    tip = data.site_xpos[idx["tip"]]
    fixture_rotation = data.xmat[idx["fixture"]].reshape(3, 3)
    local = fixture_rotation.T @ (tip - data.xpos[idx["fixture"]])
    axis = data.xmat[idx["peg"]].reshape(3, 3)[:, 2]
    tilt = np.rad2deg(np.arccos(np.clip(axis @ fixture_rotation[:, 2], -1, 1)))
    jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, jp, jr, idx["tip"])
    speed = np.linalg.norm(jp @ data.qvel)
    finger = np.zeros(2)
    force, moment, load = np.zeros(3), np.zeros(3), np.zeros(6)
    normal = penetration = ground = 0.0
    # Only actual finger contacts can support a bilateral grasp; free-object constraints cannot count as grip.
    for number, contact in enumerate(data.contact):
        if contact.efc_address < 0 or not ({contact.geom1, contact.geom2} & idx["peg_geoms"]):
            continue
        other = contact.geom2 if contact.geom1 in idx["peg_geoms"] else contact.geom1
        body = model.geom_bodyid[other]
        mujoco.mj_contactForce(model, data, number, load)
        for slot, name in enumerate(("left", "right")):
            if body == idx[name]:
                finger[slot] += abs(load[0])
        if other not in idx["walls"]:
            if body not in (idx["left"], idx["right"], idx["hand"]):
                ground += abs(load[0])
            continue
        sign = -1.0 if contact.geom1 in idx["peg_geoms"] else 1.0
        rotation = contact.frame.reshape(3, 3).T
        f, t = sign * (rotation @ load[:3]), sign * (rotation @ load[3:])
        force += f
        moment += t + np.cross(contact.pos - tip, f)
        normal += abs(load[0])
        penetration = max(penetration, -contact.dist)
    # Relative object translation is a slip diagnostic rather than a fictitious attachment constraint.
    relative = data.xmat[idx["hand"]].reshape(3, 3).T @ (
        data.xpos[idx["peg"]] - data.xpos[idx["hand"]]
    )
    return np.r_[
        -local[2],
        np.linalg.norm(local[:2]),
        tilt,
        speed,
        finger,
        force,
        moment,
        normal,
        penetration,
        ground,
        relative,
        tip,
    ]


def record(model, data, idx, control, trace, phase):
    """
    Apply a native reference and append a pre-step physical sample.

    Parameters:
        model: Native model.
        data: Mutable physical state.
        idx: Object and robot indices.
        control: Eight unmodified actuator references.
        trace: Mutable trajectory dictionary.
        phase: Preparation or insertion phase label.
    Returns:
        None; writes references and appends measurements without stepping.
    Raises:
        RuntimeError: Hidden forces or numerical instability appear.
    """
    data.ctrl[:] = control
    mujoco.mj_forward(model, data)
    if np.any(data.qfrc_applied) or np.any(data.xfrc_applied):
        raise RuntimeError("External applied forces are forbidden")
    if any(w.number for w in data.warning) or not np.isfinite(data.qpos).all():
        raise RuntimeError("Numerical instability")
    for key, value in dict(
        q=data.qpos.copy(),
        v=data.qvel.copy(),
        control=data.ctrl.copy(),
        measure=measure(model, data, idx),
        phase=phase,
        time=data.time,
    ).items():
        trace[key].append(value)


def empty_trace():
    """
    Allocate trajectory containers with fixed semantic columns.

    Parameters:
        None.
    Returns:
        Empty trace dictionary.
    """
    return {key: [] for key in ("q", "v", "control", "measure", "phase", "time")}


def prepare(folder, scene):
    """
    Physically grasp, lift and align the free peg and save a reusable full dynamic state.

    Parameters:
        folder: Experiment directory with frozen path.
        scene: Fixture configuration.
    Returns:
        Preparation diagnostics and an exact restorable integration state.
    Raises:
        RuntimeError: Native actuators change or the peg is not independently free.
    """
    out = folder / ("scene%02d" % scene["id"])
    out.mkdir(exist_ok=True)
    xml = make_scene(out / "scene.xml", scene)
    model = mujoco.MjModel.from_xml_path(str(xml))
    data, idx = mujoco.MjData(model), indices(model)
    native = mujoco.MjModel.from_xml_path(str(ROOT / "cache/projects/2026_gr00t_droid/scene.xml"))
    for name in (
        "actuator_gainprm",
        "actuator_biasprm",
        "actuator_forcerange",
        "actuator_ctrlrange",
    ):
        if not np.array_equal(getattr(model, name), getattr(native, name)):
            raise RuntimeError("Native actuator modified")
    if model.neq != native.neq or model.body_parentid[idx["peg"]] != 0:
        raise RuntimeError("Peg attached or additional equality constraint introduced")
    path = np.load(folder / "path.npz")
    data.qpos[idx["arm"]] = path["initial_q"]
    for name in ("finger_joint1", "finger_joint2"):
        data.qpos[model.joint(name).qposadr[0]] = 0.04
    data.ctrl[:] = path["initial"]
    # Initial setup is the only state placement; all subsequent peg movement is produced by gravity and contacts.
    mujoco.mj_forward(model, data)
    trace = empty_trace()
    for _ in range(250):
        record(model, data, idx, path["initial"], trace, "initial_settle")
        mujoco.mj_step(model, data)
    # Smooth only the common pickup preparation; insertion uses one frozen cubic reference curve for all speed conditions.
    times = np.arange(len(path["preparation"]) + 1) / 15
    references = np.vstack([path["initial"][:7], path["preparation"][:, :7]])
    spline = CubicSpline(times, references, axis=0, bc_type=((1, np.zeros(7)), (1, np.zeros(7))))
    for tick in range(int(round(times[-1] / DT))):
        time = tick * DT
        k = min(int(time * 15), len(path["preparation"]) - 1)
        control = np.r_[spline(time), path["preparation"][k, 7]]
        record(model, data, idx, control, trace, str(path["preparation_phase"][k]))
        mujoco.mj_step(model, data)
    record(model, data, idx, path["preparation"][-1], trace, "ready")
    m = np.array(trace["measure"])
    ready = m[-51:]
    bilateral = (ready[:, 4] > 0.001) & (ready[:, 5] > 0.001)
    lifted = ready[:, 20] > 0.17
    isolated = ready[:, 14] < 1e-6
    aligned = (ready[:, 1] < 0.003) & (ready[:, 2] < 3.0)
    good = bool(bilateral.all() and lifted.all() and isolated.all() and aligned.all())
    # mjSTATE_INTEGRATION includes warmstarts, controls and integration history for exact paired branching.
    state = np.empty(mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_INTEGRATION))
    mujoco.mj_getState(model, data, state, mujoco.mjtState.mjSTATE_INTEGRATION)
    np.savez_compressed(
        out / "preparation.npz", **{k: np.array(v) for k, v in trace.items()}, state=state
    )
    result = dict(
        scene=scene,
        ready=good,
        final_measure=m[-1].tolist(),
        bilateral_last100ms=bool(bilateral.all()),
        unsupported_last100ms=bool(isolated.all()),
        aligned_last100ms=bool(aligned.all()),
        tip_above170mm_last100ms=bool(lifted.all()),
        state_sha256=hashlib.sha256(state.tobytes()).hexdigest(),
        actuator_parity=True,
        peg_free_body=True,
        extra_equalities=0,
        applied_forces_zero=True,
    )
    save(out / "preparation.json", result)
    return result


def gates(values):
    """
    Score actual insertion separately from bilateral grip and rest.

    Parameters:
        values: Matrix of measured free-object states and contacts.
    Returns:
        Geometry-only, grasp-maintained and settled insertion predicates.
    """
    geometric = (values[:, 0] >= 0.025) & (values[:, 1] <= 0.0015) & (values[:, 2] <= 3.0)
    grip = (values[:, 4] > 0.001) & (values[:, 5] > 0.001)
    return geometric, geometric & grip, geometric & grip & (values[:, 3] <= 0.005)


def execute(job):
    """
    Replay a speed condition from an identical physically prepared integration state.

    Parameters:
        job: Experiment directory, scene ID and duration factor.
    Returns:
        Physical metrics and success summary; saves raw trajectory.
    Raises:
        RuntimeError: A comparison starts without a validated unsupported bilateral grasp.
    """
    folder, scene_id, factor = job
    folder = Path(folder)
    source = folder / ("scene%02d" % scene_id)
    prep = json.loads((source / "preparation.json").read_text())
    if not prep["ready"]:
        raise RuntimeError("Preparation has not achieved a physical grasp")
    model = mujoco.MjModel.from_xml_path(str(source / "scene.xml"))
    data, idx = mujoco.MjData(model), indices(model)
    state = np.load(source / "preparation.npz")["state"]
    mujoco.mj_setState(model, data, state, mujoco.mjtState.mjSTATE_INTEGRATION)
    path = np.load(folder / "path.npz")["insertion"]
    durations = ticks_for(factor, len(path))
    # Hold the geometric reference curve fixed and vary only its phase rate, avoiding15Hz step impacts.
    start = np.load(folder / "path.npz")["preparation"][-1]
    nodes = np.vstack([start[:7], path[:, :7]])
    curve = CubicSpline(
        np.linspace(0.0, 1.0, len(nodes)),
        nodes,
        axis=0,
        bc_type=((1, np.zeros(7)), (1, np.zeros(7))),
    )
    phase = np.arange(1, int(durations.sum()) + 1) / durations.sum()
    controls = np.c_[curve(phase), np.zeros(len(phase))]
    prefix = len(controls)
    trace = empty_trace()
    # No clipping, replanning or object-state correction changes the command sequence at any speed.
    for tick in range(prefix + 1001):
        control = controls[min(tick, prefix - 1)]
        record(model, data, idx, control, trace, "insert" if tick < prefix else "hold")
        if tick < prefix + 1000:
            mujoco.mj_step(model, data)
    values = np.array(trace["measure"])
    geometric, grasped, settled = gates(values)
    endpoint = prefix + 250
    f = np.linalg.norm(values[: endpoint + 1, 6:9], axis=1)
    window = slice(endpoint - 50, endpoint + 1)
    result = dict(
        scene=scene_id,
        factor=factor,
        prefix_seconds=prefix * DT,
        total_seconds=endpoint * DT,
        geometry_success=stable_at(geometric, endpoint),
        grasped_success=stable_at(grasped, endpoint),
        settled_success=stable_at(settled, endpoint),
        success_by_hold={
            str(t): dict(
                geometry=stable_at(geometric, prefix + int(round(t / DT))),
                grasped=stable_at(grasped, prefix + int(round(t / DT))),
                settled=stable_at(settled, prefix + int(round(t / DT))),
            )
            for t in (0.5, 1.0, 2.0)
        },
        force_peak_N=float(f.max()),
        normal_sum_peak_N=float(values[: endpoint + 1, 12].max()),
        force_norm_impulse_Ns=float(np.trapezoid(f, dx=DT)),
        penetration_peak_m=float(values[: endpoint + 1, 13].max()),
        bilateral_fraction=float(
            np.mean((values[:endpoint, 4] > 0.001) & (values[:endpoint, 5] > 0.001))
        ),
        relative_slip_peak_m=float(
            np.linalg.norm(values[: endpoint + 1, 15:18] - values[0, 15:18], axis=1).max()
        ),
        final_measure=values[endpoint].tolist(),
        state_sha256=hashlib.sha256(state.tobytes()).hexdigest(),
        command_sha256=hashlib.sha256(path.tobytes()).hexdigest(),
        failure_counts=dict(
            shallow=int(np.sum(values[window, 0] < 0.025)),
            lateral=int(np.sum(values[window, 1] > 0.0015)),
            tilt=int(np.sum(values[window, 2] > 3.0)),
            grip=int(np.sum(~((values[window, 4] > 0.001) & (values[window, 5] > 0.001)))),
            moving=int(np.sum(values[window, 3] > 0.005)),
        ),
        numerical_warnings=[int(w.number) for w in data.warning],
    )
    out = folder / ("scene%02d_factor%g" % (scene_id, factor))
    out.mkdir(exist_ok=False)
    np.savez_compressed(
        out / "physical.npz",
        **{k: np.array(v) for k, v in trace.items()},
        prefix=prefix,
        durations=durations,
        path_phase=phase,
    )
    save(out / "result.json", result)
    return result


def main():
    """
    Generate references, validate physical preparation or run paired insertion trials.

    Parameters:
        None; reads explicit command-line stage and experiment names.
    Returns:
        None; writes project-owned cache outputs.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="grasped_peg_smoke1")
    parser.add_argument("--stage", choices=("path", "prepare", "run"), required=True)
    parser.add_argument("--scene-count", type=int, default=1)
    parser.add_argument("--factors", nargs="+", type=float, default=[1.0])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    folder = BASE / args.out
    folder.mkdir(parents=True, exist_ok=True)
    if args.stage == "path":
        spec = protocol()
        save(folder / "protocol.json", spec)
        xml = make_scene(folder / "nominal_scene.xml", spec["scenes"][0])
        save(folder / "path_validation.json", create_path(xml, folder / "path.npz"))
        return
    spec = json.loads((folder / "protocol.json").read_text())
    if args.stage == "run" and args.scene_count > 1:
        review = json.loads((folder / "baseline_review.json").read_text())
        if not review["visual_grasp_and_insertion_verified"]:
            raise RuntimeError("Baseline video must be reviewed before the speed sweep")
    if args.stage == "prepare":
        results = [prepare(folder, scene) for scene in spec["scenes"][: args.scene_count]]
        save(folder / "preparation_results.json", results)
    else:
        jobs = [(str(folder), i, f) for i in range(args.scene_count) for f in args.factors]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(execute, jobs))
        save(folder / "results.json", results)
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
