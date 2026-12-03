"""Task-phase safety margins for the RoboCasa retiming experiment (metres)."""

from dataclasses import dataclass
from itertools import product
import numpy as np

from .casa_episode import (
    AMPLITUDE,
    CASA_CENTER,
    CASA_SCALES,
    DELTA_G,
    DEMO_FRAME_MS,
    FRAME_UNITS,
    HORIZON,
    MOTION_SCALE_M,
    NOISE,
    SETTINGS as BASE_SETTINGS,
    CasaEpisode,
    CommandGP,
    choose,
    confidence_multiplier,
    features,
    task_contact,
)

PHASES = ("approach", "extract", "carry", "place")
APPROACH, EXTRACT, CARRY, PLACE = range(4)
PROBE_PHASES = (APPROACH, CARRY)
SPEEDS = (1.00, 1.05, 1.10, 1.25)
PLANS = np.array(list(product(SPEEDS, repeat=HORIZON)))
COMMAND_MS_BY_TASK = {"PickPlaceCabinetToCounter": 50, "PickPlaceDrawerToCounter": 60}
CONTROL_MS = DEMO_FRAME_MS
# Insert hold duration before progress, height and speed in the phase GP input.
PHASE_CENTER = np.insert(CASA_CENTER, len(CASA_CENTER) - 3, 0.0)
PHASE_SCALES = np.insert(CASA_SCALES, len(CASA_SCALES) - 3, 1.0)
LOSS_GRACE_MS = 100
POLICY_CASES = 50
PROBE_START = 30  # Keep the same ten diagnostic scenes as in the four-hour design.
PROBE_CASES = 10
COLLECTION_BUDGETS = (8, 16, 24)
ALLOWANCE = 0.005
FAIL = -0.025
CAP = 0.05
SETTINGS = {k: v for k, v in BASE_SETTINGS.items() if not k.startswith("g_")}
SETTINGS.update(
    protocol="casa-phase-margin-v7-native50",
    measurement_protocol="heldout-f-and-observed-query-horizon-v1",
    speeds=SPEEDS,
    allowance_m=ALLOWANCE,
    event_failure_m=FAIL,
    margin_cap_m=CAP,
    loss_grace_ms=LOSS_GRACE_MS,
    g_noise_m=float(NOISE[1]),
    calibration="max per phase on successful fixed initialization only",
    f_target="endpoint change in gripper-object distance (approach/place) or in-hand slip (extract/carry), m",
    probe_method="paired_phase_speed_sweep",
    min_command_ms=CONTROL_MS,
    command_clock="global deadlines rounded up to native ticks; condition on scheduled hold",
    round_target=200,
    primary_control_ms=CONTROL_MS,
    policy_cases=POLICY_CASES,
    holdout=POLICY_CASES + PROBE_CASES,
    probe_start=PROBE_START,
    check_budgets=COLLECTION_BUDGETS,
    probe_phases=[PHASES[p] for p in PROBE_PHASES],
    empty_plan="one logged nominal command",
)


def plan_control_ticks(elapsed_ticks, command_ms, horizon=HORIZON):
    """Map upcoming policy deadlines to native ticks on the episode clock."""
    if command_ms < CONTROL_MS:
        raise ValueError(
            f"Speed commands must span at least one native control tick ({CONTROL_MS} ms)"
        )
    next_round = elapsed_ticks * CONTROL_MS // command_ms + 1
    holds = []
    previous = elapsed_ticks
    for i in range(next_round, next_round + horizon):
        deadline = (i * command_ms + CONTROL_MS - 1) // CONTROL_MS
        holds.append(deadline - previous)
        previous = deadline
    return holds


def in_box(position, corners):
    axes = corners[1:] - corners[0]
    coords = axes @ (position - corners[0])
    return bool(np.all(coords >= 0.0) and np.all(coords <= np.sum(axes * axes, axis=1)))


class SourceRegion:
    def __init__(self, env, task):
        self.env = env
        if task == "PickPlaceDrawerToCounter":
            # The four int_p* sites can be tiny template placeholders in these
            # recorded XMLs. RoboCasa updates its drawer bounds from reg_int.
            self.geom = env.sim.model.geom_name2id(env.drawer.naming_prefix + "reg_int")
            self.fixed = None
        else:
            self.fixed = np.array(env.cab.get_ext_sites(relative=False))

    def contains(self, position):
        if self.fixed is not None:
            return in_box(position, self.fixed)
        data = self.env.sim.data
        local = data.geom_xmat[self.geom].reshape(3, 3).T @ (position - data.geom_xpos[self.geom])
        return bool(np.all(abs(local) <= self.env.sim.model.geom_size[self.geom]))


class Monitor:
    def __init__(self, env, task):
        self.env, self.task = env, task
        self.region = SourceRegion(env, task)
        self.site = env.robots[0].eef_site_id["right"]
        self.body = env.obj_body_id["obj"]
        self.grip_origin = None
        self.exited = self.placing = self.was_closing = False
        self.close_distance = None
        self.grasp_distance = None
        self.lost_ticks = 0
        self.sense()
        self.initial_z = self.z

    def sense(self):
        data = self.env.sim.data
        pos = data.body_xpos[self.body]
        self.z = float(pos[2])
        self.inside = self.region.contains(pos)
        self.contact = task_contact(self.env, self.task)
        self.relative = data.site_xmat[self.site].reshape(3, 3).T @ (
            pos - data.site_xpos[self.site]
        )
        if self.grip_origin is None and self.was_closing and self.contact.grasped:
            self.grip_origin = self.relative.copy()
            self.grasp_distance = self.close_distance
            if self.grasp_distance is None:
                self.grasp_distance = self.contact.gripper_distance
        self.slip = (
            0.0
            if self.grip_origin is None
            else float(np.linalg.norm(self.relative - self.grip_origin))
        )
        if self.grip_origin is not None:
            self.exited |= not self.inside
            self.placing |= self.exited and self.contact.on_counter
        if self.contact.grasped or self.contact.on_counter:
            self.lost_ticks = 0
        elif self.grip_origin is not None:
            self.lost_ticks += 1

    def stage(self, closing):
        if self.grip_origin is None:
            return APPROACH
        if self.placing or (self.exited and self.was_closing and not closing):
            return PLACE
        return CARRY if self.exited else EXTRACT

    def command_started(self, closing):
        if closing and not self.was_closing and self.grip_origin is None:
            self.close_distance = self.contact.gripper_distance
        if self.exited and self.was_closing and not closing:
            self.placing = True
        self.was_closing = closing


@dataclass
class Command:
    phase: int
    x: np.ndarray
    delta_m: float
    cost: float
    broken: bool
    start: float
    end: float
    predicted_lcb: float | None = None
    predicted_delta_m: float | None = None
    block_certified: bool | None = None


def phase_distance(monitor, phase):
    if phase in (EXTRACT, CARRY):
        return monitor.slip
    return monitor.contact.gripper_distance


def margin(command, limits):
    if command.broken:
        return FAIL
    # The placement cost is 0.25 m minus the final separation, with target support required.
    threshold = 0.0 if command.phase == PLACE else limits[command.phase]
    return float(np.clip(threshold - command.cost, -CAP, CAP))


def calibrate(trajectories):
    limits = []
    for phase in (APPROACH, EXTRACT, CARRY):
        peaks = [
            max(row.cost for row in rows if row.phase == phase and not row.broken)
            for rows, success in trajectories
            if success and any(row.phase == phase and not row.broken for row in rows)
        ]
        limits.append(max(peaks) + ALLOWANCE if peaks else None)
    return limits


def has_limit(limits, phase):
    return limits is not None and (phase == PLACE or limits[phase] is not None)


def fit_safety(model, rows, limits, delayed=False):
    if not rows or not has_limit(limits, rows[0].phase):
        return
    # A closing event or final retreat supplies a single label to the preceding commands.
    factor = len(rows) if delayed else 1
    for start in range(0, len(rows), 32):
        part = rows[start : start + 32]
        phi = model.features(np.stack([row.x for row in part]))
        model.observe_output(1, phi, np.array([margin(row, limits) for row in part]), factor)


def pack(rows):
    return np.array([[row.phase, row.delta_m, row.cost, row.broken, *row.x] for row in rows])


def unpack(matrix):
    return [
        Command(int(p), np.array(x), delta_m, cost, bool(bad), 0.0, 0.0)
        for p, delta_m, cost, bad, *x in matrix
    ]


def transition_errors(rows, models):
    errors = {}
    for phase, model in enumerate(models):
        part = [r for r in rows if r.phase == phase]
        if part:
            observed = np.array([r.delta_m for r in part])
            predicted, _ = model.predict(np.stack([r.x for r in part]))
            residual = predicted[:, 0] - observed
            errors[PHASES[phase]] = dict(
                commands=len(part),
                absolute_error_m=float(np.abs(residual).sum()),
                zero_change_error_m=float(np.abs(observed).sum()),
                squared_error_m2=float(residual @ residual),
                zero_change_squared_m2=float(observed @ observed),
            )
    return errors


def query_safety(rows, starts, limits):
    # Delayed approach and placement labels have already been finalized here.
    observed = [
        margin(r, limits) if r.broken or r.phase == PLACE or has_limit(limits, r.phase) else None
        for r in rows
    ]
    counts = {}
    for start, source in starts:
        group = counts.setdefault(
            source,
            dict(
                queries=0,
                short=0,
                unlabelled=0,
                excluded_with_violation=0,
                eligible=0,
                violations=0,
                initially_safe=0,
                delayed_violations=0,
            ),
        )
        group["queries"] += 1
        window = observed[start : start + HORIZON]
        violated = any(g is not None and g < 0 for g in window)
        if len(window) < HORIZON or None in window:
            group["short" if len(window) < HORIZON else "unlabelled"] += 1
            group["excluded_with_violation"] += int(violated)
            continue
        group["eligible"] += 1
        group["violations"] += int(violated)
        if window[0] >= 0:
            group["initially_safe"] += 1
            group["delayed_violations"] += int(violated)
    return counts


def models_from(state):
    models = [
        CommandGP(p, PHASE_CENTER, PHASE_SCALES, AMPLITUDE, NOISE) for p in range(len(PHASES))
    ]
    if "weights" in state.arrays:
        for i, model in enumerate(models):
            model.weights, model.cov = (
                state.arrays["weights"][i].copy(),
                state.arrays["cov"][i].copy(),
            )
    return models


class PhaseEpisode(CasaEpisode):
    @staticmethod
    def score_reference(state, reference):
        rows = unpack(reference["command_rows"])
        return dict(
            transition_errors=transition_errors(rows, models_from(state)),
            query_safety=query_safety(rows, reference["query_starts"], state.metadata["limits"]),
        )

    def __init__(self, task, seed):
        super().__init__(task, seed, holdout=SETTINGS["holdout"])
        self.probe_demo = int(self.test[PROBE_START + seed - 1])
        self.test = np.concatenate(
            (self.test[:PROBE_START], self.test[PROBE_START + PROBE_CASES :])
        )

    def rollout(
        self,
        demo,
        req,
        models,
        limits,
        *,
        policy="fixed",
        learn=False,
        t=1,
        revisit=False,
        interval=None,
        probe_phases=(),
        intervention_speed=1.0,
    ):
        plan_ticks = plan_control_ticks(0, req.command_ms)
        path = self.reset(demo)
        env = self.env
        monitor = Monitor(env, self.task)
        length = len(path.actions)
        surface = max(p[2] for p in env.counter.get_ext_sites(relative=False))
        layout = np.clip((monitor.z - surface) / 0.3, -2, 2), length / 600
        rng = np.random.default_rng(req.policy_seed)
        pos, steps, blocks, fallback = 0.0, 0, 0, 0
        slots = np.zeros((4, len(SPEEDS)), dtype=int)
        rows, approach_rows, place_rows = [], [], []
        query_starts = []
        phase_windows = {}
        prefix_states = {}
        success = False
        while pos < length and not success:
            end = path.endpoint(pos)
            if interval is not None:
                end = min([end] + [bound for bound in interval if bound > pos])
            action = path.actions[int(pos)]
            closing = bool(action[6] > 0)
            phase = monitor.stage(closing)
            in_window = interval is None or interval[0] <= pos < interval[1]
            probe_entry = None
            if (
                phase in probe_phases
                and phase not in prefix_states
                and (interval is None or pos == interval[0])
            ):
                prefix_states[phase] = env.sim.get_state().flatten().copy()
                probe_entry = pos
            model = models[phase]

            # The distance input follows the active phase (close distance, slip, or retreat).
            def context():
                return (
                    *layout,
                    closing,
                    monitor.inside,
                    monitor.contact.grasped,
                    monitor.contact.on_counter,
                    phase_distance(monitor, phase) / MOTION_SCALE_M,
                    (end - pos) / length,
                )

            if policy == "fixed":
                source = "fixed"
                accelerate = (
                    interval is not None
                    and in_window
                    and (not probe_phases or phase in probe_phases)
                )
                speed = intervention_speed if accelerate else 1.0
                plan = [speed] * HORIZON
            else:
                source = "selected"
                plan = []
                if has_limit(limits, phase):
                    plan = choose(
                        model,
                        context(),
                        pos,
                        end,
                        length,
                        monitor.z - monitor.initial_z,
                        plan_ticks,
                        t,
                        policy,
                        rng,
                        revisit and blocks == 0,
                        noise=NOISE,
                        plans=PLANS,
                        predict_phase_distance=True,
                    )
                if not plan:
                    source = "fallback"
                    fallback += 1
                    plan = [1.0]
            blocks += 1
            query_starts.append((len(rows), source))
            for speed, ticks in zip(plan, plan_ticks):
                start, start_distance = pos, phase_distance(monitor, phase)
                step_units = round(speed * FRAME_UNITS)
                units = round((end - pos) * FRAME_UNITS)
                duration = min(ticks, (units + step_units - 1) // step_units)
                x = features(
                    context(),
                    pos / length,
                    monitor.z - monitor.initial_z,
                    speed,
                    command_ticks=duration,
                )[0]
                predicted_lcb = predicted_delta = None
                block_certified = None
                if phase in probe_phases and in_window:
                    mean, sd = model.predict(x[None, :])
                    predicted_delta = float(mean[0, 0])
                    if has_limit(limits, phase):
                        predicted_lcb = float(
                            mean[0, 1] - confidence_multiplier(t, DELTA_G) * sd[0, 1]
                        )
                        if start == probe_entry:
                            # Padding past a known command boundary is always nominal.
                            count = np.searchsorted(np.cumsum(plan_ticks) * step_units, units) + 1
                            prescribed = np.ones((1, HORIZON))
                            prescribed[0, :count] = speed
                            block_certified = bool(
                                choose(
                                    model,
                                    context(),
                                    pos,
                                    end,
                                    length,
                                    monitor.z - monitor.initial_z,
                                    plan_ticks,
                                    t,
                                    "deploy",
                                    rng,
                                    False,
                                    noise=NOISE,
                                    plans=prescribed,
                                    predict_phase_distance=True,
                                )
                            )
                monitor.command_started(closing)
                worst_slip, broken = monitor.slip, False
                for _ in range(duration):
                    next_pos = min(end, (round(pos * FRAME_UNITS) + step_units) / FRAME_UNITS)
                    env.step(path.action(pos, next_pos))
                    pos = next_pos
                    steps += 1
                    monitor.sense()
                    success = bool(env._check_success())
                    if phase in (EXTRACT, CARRY) and not monitor.contact.on_counter:
                        worst_slip = max(worst_slip, monitor.slip)
                        broken |= monitor.lost_ticks * CONTROL_MS >= LOSS_GRACE_MS
                    if success or pos >= end or monitor.stage(closing) != phase:
                        break
                # Even when this command ends at a phase change, its two distance
                # measurements must use its starting phase's physical quantity.
                delta = phase_distance(monitor, phase) - start_distance
                row = Command(
                    phase,
                    x,
                    delta,
                    worst_slip,
                    broken,
                    start,
                    pos,
                    predicted_lcb,
                    predicted_delta,
                    block_certified,
                )
                if phase == EXTRACT and pos >= length and not monitor.exited and not success:
                    row.broken = True
                rows.append(row)
                slots[phase, SPEEDS.index(speed)] += 1
                if phase not in phase_windows:
                    phase_windows[phase] = [start, pos]
                elif phase_windows[phase][1] == start:
                    phase_windows[phase][1] = pos
                if phase == APPROACH:
                    approach_rows.append(row)
                elif phase == PLACE:
                    place_rows.append(row)
                elif learn:
                    fit_safety(model, [row], limits)
                if learn:
                    model.observe_output(0, model.features(x[None, :]), np.array([row.delta_m]))
                if approach_rows and (monitor.grip_origin is not None or success or pos >= length):
                    for r in approach_rows:
                        r.cost = (
                            monitor.grasp_distance if monitor.grasp_distance is not None else 0.0
                        )
                        r.broken = monitor.grip_origin is None
                    if learn:
                        fit_safety(models[APPROACH], approach_rows, limits, delayed=True)
                    approach_rows.clear()
                if success or pos >= end or monitor.stage(closing) != phase:
                    break
            if learn:
                t += 1
            plan_ticks = plan_control_ticks(steps, req.command_ms)
        for row in place_rows:
            row.cost = 0.25 - monitor.contact.gripper_distance
            row.broken = not monitor.contact.on_counter
        if learn:
            fit_safety(models[PLACE], place_rows, limits, delayed=True)
        result = dict(
            success=success,
            status="success" if success else "path_ended",
            seconds=steps * CONTROL_MS / 1000,
            control_ms=CONTROL_MS,
            command_ms=req.command_ms,
            control_ticks=steps,
            commands=len(rows),
            queries=blocks,
            demo=int(demo),
            revisit=revisit,
            fallback_blocks=fallback,
            speed_slots=slots.sum(axis=0).tolist(),
            phase_speed_slots=dict(zip(PHASES, slots.tolist())),
            grasped=monitor.grip_origin is not None,
            exited=monitor.exited,
            final_on_counter=monitor.contact.on_counter,
            final_distance_m=monitor.contact.gripper_distance,
        )
        if req.split == "test" and policy == "fixed":
            result["metric_reference"] = dict(
                command_rows=pack(rows).tolist(), query_starts=query_starts
            )
        if req.split in ("train", "test") and policy != "fixed":
            result["query_safety"] = query_safety(rows, query_starts, limits)
        if policy == "deploy":
            result["transition_errors"] = transition_errors(rows, models)
        return result, rows, phase_windows, prefix_states

    def __call__(self, req, state):
        demo = int(
            {"init": self.initial, "train": self.train, "test": self.test}[req.split][req.case]
        )
        models = models_from(state)
        limits = state.metadata.get("limits")
        t = state.metadata.get("queries", 0) + 1
        anchors = state.metadata.get("anchors", [])
        revisit = False
        if req.split == "train" and anchors:
            starts = np.array([x for _, x in anchors])
            mean, sd = models[APPROACH].predict(starts)
            uncertainty = (sd / AMPLITUDE).max(axis=1)
            j = int(np.argmax(uncertainty))
            if (
                uncertainty[j] > 1 / np.log(np.e + t)
                and mean[j, 1] >= confidence_multiplier(t, DELTA_G) * sd[j, 1]
            ):
                demo, revisit = anchors[j][0], True
        policy = req.method if req.split == "train" or req.method == "fixed" else "deploy"
        result, rows, _, _ = self.rollout(
            demo,
            req,
            models,
            limits,
            policy=policy,
            learn=req.split == "train",
            t=t,
            revisit=revisit,
        )
        if req.split == "init":
            state.arrays[f"init_{req.case}"] = pack(rows)
            state.metadata.setdefault("init_success", []).append(result["success"])
            if result["success"]:
                state.metadata.setdefault("anchors", []).append([demo, rows[0].x.tolist()])
            if req.case == len(self.initial) - 1:
                trajectories = [
                    (unpack(state.arrays.pop(f"init_{i}")), good)
                    for i, good in enumerate(state.metadata["init_success"])
                ]
                limits = state.metadata["limits"] = calibrate(trajectories)
                for trajectory, _ in trajectories:
                    for p, model in enumerate(models):
                        part = [r for r in trajectory if r.phase == p]
                        if part:
                            for i in range(0, len(part), 32):
                                chunk = part[i : i + 32]
                                model.observe_output(
                                    0,
                                    model.features(np.stack([r.x for r in chunk])),
                                    np.array([r.delta_m for r in chunk]),
                                )
                            fit_safety(model, part, limits, delayed=p in (APPROACH, PLACE))
                result["calibrated_limits_m"] = limits
        if req.split == "train":
            state.metadata["queries"] = t + result["queries"] - 1
        if req.split != "test":
            state.arrays.update(
                weights=np.stack([m.weights for m in models]), cov=np.stack([m.cov for m in models])
            )
        return result

    def paired_probe(self, req, state):
        # Probe scenes are fixed holdouts; neither branch updates the training state.
        models, limits = models_from(state), state.metadata["limits"]

        def replay(speed, phases, interval=None):
            self.close()
            return self.rollout(
                self.probe_demo,
                req,
                models,
                limits,
                interval=interval,
                probe_phases=phases,
                intervention_speed=speed,
            )

        base, base_rows, windows, starts = replay(1.0, PROBE_PHASES)
        probes = []
        for phase in PROBE_PHASES:
            branches = []
            probe = dict(phase=PHASES[phase], branches=branches, all_speeds_matched=False)
            probes.append(probe)
            if phase not in windows or (phase == APPROACH and not base["grasped"]):
                reason = (
                    "reference_no_grasp" if phase == APPROACH else "reference_phase_not_reached"
                )
                branches.extend(dict(speed=s, valid=False, reason=reason) for s in SPEEDS[1:])
                continue
            window = windows[phase]
            probe.update(
                interval=window, baseline_window=probe_window(base_rows, phase, window, limits)
            )
            for speed in SPEEDS[1:]:
                fast, rows, stages, other = replay(speed, (phase,), window)
                matched = phase in other and np.allclose(
                    starts[phase], other[phase], atol=1e-10, rtol=0
                )
                grasped_in_window = None
                if phase == APPROACH:
                    grasped_in_window = bool(fast["grasped"] and stages[APPROACH][1] <= window[1])
                branches.append(
                    dict(
                        speed=speed,
                        valid=bool(matched),
                        reason="matched" if matched else "prefix_mismatch",
                        accelerated=fast,
                        accelerated_window=probe_window(rows, phase, window, limits),
                        grasped_by_window_end=grasped_in_window,
                    )
                )
            probe["all_speeds_matched"] = all(b["valid"] for b in branches)
        return dict(demo=self.probe_demo, baseline=base, limits_m=limits, phase_probes=probes)


def probe_window(rows, phase, window, limits):
    part = [r for r in rows if r.phase == phase and window[0] <= r.start < window[1]]
    observed = [margin(r, limits) for r in part if has_limit(limits, phase)]
    bounds = [r.predicted_lcb for r in part if r.predicted_lcb is not None]
    errors = [abs(r.predicted_delta_m - r.delta_m) for r in part if r.predicted_delta_m is not None]
    return dict(
        commands=len(part),
        min_g_m=min(observed, default=None),
        entry_lcb_m=part[0].predicted_lcb if part else None,
        entry_block_certified=part[0].block_certified if part else None,
        min_precommand_lcb_m=min(bounds, default=None),
        complete_margins=bool(part) and len(observed) == len(part),
        event_violation=any(r.broken for r in part) if part else None,
        f_mae_m=float(np.mean(errors)) if errors else None,
    )
