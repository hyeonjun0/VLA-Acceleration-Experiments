"""Trajectory-query FA-SAL for the four-phase shelf task (paper Appendix B/H)."""

from dataclasses import asdict, dataclass
from itertools import product

import numpy as np
from shelf_speed_policy import (
    AMPLITUDE,
    NOISE,
    DELTA_F,
    DELTA_G,
    DEFAULT_SCALES,
    DOMAIN_SIZE,
    EVALUATION_ROUND,
    L_X,
    L_Y,
    L_F,
    SLOPE_STEP_M,
    confidence_multiplier,
    safety_lcb,
)
from shelf_scene import START, LIFT
from shelf_task import PHASES, SPEEDS

PROFILES = np.array(list(product(SPEEDS, repeat=len(PHASES))))


@dataclass
class Rollouts:
    speeds: np.ndarray
    states: np.ndarray
    margins: np.ndarray
    information_score: np.ndarray
    nominal_motion_s: np.ndarray
    lcb: np.ndarray
    error: np.ndarray
    lcb_slope: float

    def best(self, objective, first_speed=None):
        eligible = np.flatnonzero(self.margins.min(axis=1) >= 0)
        if first_speed is not None:
            eligible = eligible[self.speeds[eligible, 0] == first_speed]
        if not len(eligible):
            return None
        if objective == "shortest_motion":
            return eligible[np.argmin(self.nominal_motion_s[eligible])]
        return eligible[np.argmax(self.information_score[eligible])]


def lcb_lipschitz_estimate(models, context, states, errors, multiplier, action_speeds=SPEEDS):
    """Appendix H finite differences, along the only uncertain input coordinate.

    Use one common maximum across phases and speeds for this posterior and layout.
    Sample the entire scalar state interval covered by the predicted error tubes.
    """
    left = int(np.floor(np.min(states - errors) / SLOPE_STEP_M)) - 1
    right = int(np.ceil(np.max(states + errors) / SLOPE_STEP_M)) + 1
    grid = np.arange(left, right + 1) * SLOPE_STEP_M
    inputs = np.column_stack(
        (
            np.tile(context, (len(grid) * len(action_speeds), 1)),
            np.tile(grid, len(action_speeds)),
            np.repeat(action_speeds, len(grid)),
        )
    )
    slopes = []
    for model in models:
        mean, std = model.predict(inputs)
        values = safety_lcb(mean, std, multiplier).reshape(len(action_speeds), len(grid))
        slopes.append(np.max(np.abs(np.diff(values, axis=1))) / SLOPE_STEP_M)
    return float(max(slopes))


def predict_rollouts(
    models, context, slow_grasp=False, *, t=EVALUATION_ROUND, scales=DEFAULT_SCALES, profiles=None
):
    """Enumerate and screen complete command sequences on one frozen posterior."""
    speeds = PROFILES if profiles is None else np.asarray(profiles, dtype=float)
    if slow_grasp:
        speeds = speeds[speeds[:, 1] == SPEEDS[0]]
    count, horizon = speeds.shape
    states = np.zeros_like(speeds)
    lcb = np.empty_like(speeds)
    errors = np.zeros_like(speeds)  # Eq. (7), e_1 = 0.
    weight_f = confidence_multiplier(t, DELTA_F, scales.beta_f_scale)
    weight_g = confidence_multiplier(t, DELTA_G, scales.beta_g_scale)
    local_bounds = all(hasattr(model, "interval_slopes") for model in models)
    local_slopes = np.zeros_like(speeds) if local_bounds else None
    information = np.zeros((count, 2))
    for stage, model in enumerate(models):
        regressors = np.column_stack(
            (np.tile(context, (count, 1)), states[:, stage], speeds[:, stage])
        )
        distinct, back = np.unique(regressors, axis=0, return_inverse=True)
        means, deviations = model.predict(distinct)
        mean, std = means[back], deviations[back]
        lcb[:, stage] = safety_lcb(mean, std, weight_g)
        if local_bounds:
            f_slope, local_slopes[:, stage] = model.interval_slopes(
                context, speeds[:, stage], states[:, stage], errors[:, stage], weight_f, weight_g
            )
        else:
            f_slope = L_X + L_Y * L_F
        if stage + 1 < horizon:
            states[:, stage + 1] = mean[:, 0]
            errors[:, stage + 1] = f_slope * errors[:, stage] + L_Y * weight_f * std[:, 0]
        # A profile visits each independent phase GP exactly once.
        information += 0.5 * np.log1p((std / NOISE) ** 2)
    slope = (
        float(local_slopes.max())
        if local_bounds
        else lcb_lipschitz_estimate(models, context, states, errors, weight_g, np.unique(speeds))
    )
    margins = (
        lcb - (local_slopes if local_bounds else slope) * errors
    )  # Eq. (9), every stage must have nonnegative slack.
    # Preserve the existing acquisition ranking among candidates passing the new test.
    acquisition_sensitivity = 0.45
    weight = (
        2 * acquisition_sensitivity * sum(acquisition_sensitivity**k for k in range(horizon - 1))
    )
    score = 2 * np.sqrt(information[:, 1]) + weight * np.sqrt(information[:, 0])
    distances = [context[0] - 0.070 - START, 0.070, LIFT, context[0] - START]
    return Rollouts(
        speeds, states, margins, score, (distances / speeds).sum(axis=1), lcb, errors, slope
    )


@dataclass
class Reference:
    layout: np.ndarray
    speed: float
    initial_margin_m: float
    certified_steps: int = len(PHASES)

    def uncertainty(self, models):
        x = np.array([[*self.layout, 0.0, self.speed]])
        _, std = models[0].predict(x)
        return float(np.max(std[0] / AMPLITUDE))


def make_references(models, seed_layouts, *, scales=DEFAULT_SCALES):
    """Prefer the existing full-path anchors; Algorithm 2 also admits safe seed points."""
    references = []
    for context in seed_layouts:
        paths = predict_rollouts(models, context, t=1, scales=scales)
        options = []
        for speed in SPEEDS:
            i = paths.best("information_gain", first_speed=speed)
            if i is not None:
                options.append(Reference(context, speed, float(paths.margins[i].min())))
        if options:
            references.append(max(options, key=lambda ref: ref.uncertainty(models)))
    if not references:
        # Algorithm 2 requires safe reference *states*. A reference visit still needs
        # a full Eq. (9) rollout at selection time; no safe-seed execution bypass.
        weight_g = confidence_multiplier(1, DELTA_G, scales.beta_g_scale)
        for x, y in zip(models[0].x, models[0].y):
            context = np.asarray(x[:4])
            if x[4] != 0 or y[1] < 0 or not any(np.array_equal(context, c) for c in seed_layouts):
                continue
            mean, std = models[0].predict(np.asarray([x]))
            margin = float(safety_lcb(mean, std, weight_g)[0])
            if margin >= 0:
                references.append(Reference(context, x[5], margin, 1))
    return references


def select_query(
    models,
    context,
    *,
    round_number=None,
    references=(),
    slow_grasp=False,
    evaluation_round=EVALUATION_ROUND,
    scales=DEFAULT_SCALES,
):
    """Return a committed four-command plan and the diagnostics available before execution."""
    t = evaluation_round if round_number is None else round_number
    objective = "shortest_motion" if round_number is None else "information_gain"
    reference_index = None
    required_speed = None
    paths = None
    threshold = None
    max_std = None
    if round_number is not None and not references:
        objective = "no_initial_reference"
    elif round_number is not None:
        threshold = 1 / np.log(np.e + round_number)
        uncertainty = [ref.uncertainty(models) for ref in references]
        max_std = max(uncertainty)
        for idx in np.argsort(uncertainty)[::-1]:
            if uncertainty[idx] <= threshold:
                break
            ref = references[idx]
            candidates = predict_rollouts(models, ref.layout, slow_grasp, t=t, scales=scales)
            if candidates.best("information_gain", ref.speed) is not None:
                objective = "reference"
                reference_index = int(idx)
                required_speed = ref.speed
                context = ref.layout
                paths = candidates
                break
        if max_std > threshold and reference_index is None:
            objective = "reference_unavailable"
    if paths is None:
        paths = predict_rollouts(models, context, slow_grasp, t=t, scales=scales)
    i = (
        None
        if objective in ("reference_unavailable", "no_initial_reference")
        else paths.best(objective, required_speed)
    )
    record = dict(
        layout=list(context),
        objective=objective,
        round=round_number,
        reference_index=reference_index,
        reference_threshold=threshold,
        max_reference_normalized_sd=max_std,
        candidate_count=len(paths.speeds),
        feasible_count=int(np.sum(paths.margins.min(axis=1) >= 0)),
        plan=[],
    )
    record["safety"] = dict(
        t=t,
        domain_size=DOMAIN_SIZE,
        delta_f=DELTA_F,
        delta_g=DELTA_G,
        **asdict(scales),
        sqrt_beta_f=confidence_multiplier(t, DELTA_F, scales.beta_f_scale),
        sqrt_beta_g=confidence_multiplier(t, DELTA_G, scales.beta_g_scale),
        L_x=L_X,
        L_y=L_Y,
        L_f=L_F,
        L_lcb=paths.lcb_slope,
        best_min_slack_m=float(paths.margins.min(axis=1).max()),
        prefix_counts=np.sum(
            np.logical_and.accumulate(paths.margins >= 0, axis=1), axis=0
        ).tolist(),
    )
    if i is not None:
        record["information_score"] = float(paths.information_score[i])
        record["nominal_motion_s"] = float(paths.nominal_motion_s[i])
        for stage, name in enumerate(PHASES):
            record["plan"].append(
                dict(
                    phase=name,
                    speed_mps=float(paths.speeds[i, stage]),
                    predicted_state_in_m=float(paths.states[i, stage]),
                    lcb_m=float(paths.lcb[i, stage]),
                    state_error_envelope_m=float(paths.error[i, stage]),
                    certification_slack_m=float(paths.margins[i, stage]),
                )
            )
    return record
