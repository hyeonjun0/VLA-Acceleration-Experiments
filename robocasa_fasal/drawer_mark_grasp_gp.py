"""Independent exact GP posteriors for the marked drawer grasp intervention."""

from functools import lru_cache

import numpy as np
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scipy.spatial.distance import cdist

from . import drawer_mark_all_phases as trial
from .drawer_pilot import CONTROL_MS, PERIOD, plan_control_ticks
from .drawer_report import read
from .phase_safety import EXTRACT, PLACE


# Selected on the official 238-scene tuning split and locked before validation.
DEFAULT_SELECTION = "information_gain"
HORIZON = 2
G_STD_SCALE = 0.025
LEGACY_HORIZON = 8
# Model distance units are 10 cm, velocity units 0.5 m/s.
SETTINGS = dict(
    kernel="unit squared exponential on normalized inputs",
    prior_mean=0.0,
    f_noise_sd=0.03,
    g_noise_sd=0.5,
    delta=0.05,
    transition_lipschitz=1.0,
    horizon=HORIZON,
    command_ms=PERIOD,
    rates=list(trial.RATES),
    f_target="Next hand-object distance in 10 cm units",
    g_target="First official placement within 5 cm after one command then 1x: outcome minus 0.5",
    continuation="Nominal until the command boundary or horizon, frozen grasp contact",
    objective="Maximize FA-SAL Eq. 13 rollout information gain over feasible first commands; 1x fallback",
)
FASTEST_OBJECTIVE = "Fastest feasible first command during evaluation; 1x fallback"


def default_parameters(selection):
    """Official tuning split for Eq. 13; archived settings for older selectors."""
    return (HORIZON, G_STD_SCALE) if selection == "information_gain" else (LEGACY_HORIZON, 1.0)


def acquisition_weights(g_lipschitz, g_width, f_width, horizon):
    """Eq. 13 weights after dropping the common positive factor sqrt(m*C_eta)."""
    propagation = 1.0 + SETTINGS["transition_lipschitz"]
    f_weight = (
        (g_lipschitz + (g_lipschitz + g_width))
        * f_width
        * sum(propagation**r for r in range(horizon - 1))
    )
    return 2 * g_width, f_weight


class ExactGP:
    """Unit-variance, unit-length-scale SE prior with a Gaussian observation likelihood."""

    def __init__(self, x, y, noise_sd):
        self.x = np.asarray(x, dtype=float)
        self.noise_variance = noise_sd**2
        y = np.asarray(y, dtype=float)
        self.y = y
        kernel = np.exp(-0.5 * cdist(self.x, self.x, "sqeuclidean"))
        kernel.flat[:: len(kernel) + 1] += noise_sd**2
        self.factor = cholesky(kernel, lower=True)
        self.alpha = cho_solve((self.factor, True), y)
        # ||posterior mean||_H bounds its Lipschitz constant in normalized inputs.
        self.mean_lipschitz = np.sqrt(
            max(0.0, self.alpha @ y - noise_sd**2 * (self.alpha @ self.alpha))
        )

    def predict(self, x):
        cross = np.exp(-0.5 * cdist(self.x, x, "sqeuclidean"))
        projection = solve_triangular(self.factor, cross, lower=True, check_finite=False)
        variance = 1.0 - np.einsum("ij,ij->j", projection, projection)
        return self.alpha @ cross, np.sqrt(np.maximum(0.0, variance))

    def path_information_gain(self, paths):
        """Eq. 139, separately for each candidate's ordered GP query locations."""
        count, depth, features = paths.shape
        cross = np.exp(-0.5 * cdist(self.x, paths.reshape(-1, features), "sqeuclidean"))
        projection = solve_triangular(self.factor, cross, lower=True, check_finite=False)
        projection = projection.T.reshape(count, depth, len(self.x))
        diff = paths[:, :, None, :] - paths[:, None, :, :]
        prior = np.exp(-0.5 * np.einsum("nijk,nijk->nij", diff, diff))
        posterior = prior - projection @ projection.swapaxes(1, 2)
        chol = np.linalg.cholesky(np.eye(depth) + posterior / self.noise_variance)
        return np.maximum(0.0, np.log(np.diagonal(chol, axis1=1, axis2=2)).sum(axis=1))


def inputs(distance, velocity, grasped, frame, end, length, rate, hold):
    # Same measured quantities at a training fork and at an online decision.
    return np.column_stack(
        np.broadcast_arrays(
            distance,
            velocity,
            float(grasped),
            frame / length,
            np.minimum(4.0, (end - frame) / 40.0),
            (rate - 100.0) / 25.0,
            hold - 1,
        )
    )


def training_input(row):
    _, frame, tick, end, length, distance, velocity, grasped, rate = row[:9]
    hold = plan_control_ticks(tick, PERIOD, 1)[0]
    return inputs(distance / 0.02, velocity / 0.1, grasped, frame, end, length, rate, hold)[0]


def with_elapsed_ticks(x, elapsed):
    """Append the observed or planned number of native ticks since first closure."""
    if elapsed < 0:
        raise ValueError("A grasp query precedes the observed first closing command")
    return np.concatenate((x, np.full((*x.shape[:-1], 1), elapsed)), axis=-1)


@lru_cache(maxsize=20)
def phase_models(seed, phase):
    """Fit the hand–object distance and terminal outcome GPs for a single phase."""
    if phase not in (EXTRACT, PLACE):
        raise ValueError(f"Unsupported phase for this GP experiment: {phase}")
    demos = read(trial.OUT / "design.json")["training"][str(seed)]
    xf, yf, xg, yg = [], [], [], []
    for demo in demos:
        nominal = read(trial.nominal_path(demo))
        idx = nominal["sites"].get(str(phase))
        if idx is None:
            continue
        for r in nominal["rows"]:
            if r[0] == phase:
                xf.append(training_input(r))
                yf.append(r[10] / 0.02)
        for rate in trial.RATES:
            branch = read(trial.branch_path(demo, phase, rate))
            row = branch["row"]
            if (branch["demo"], branch["index"], row[:8], row[8]) != (
                demo,
                idx,
                nominal["rows"][idx][:8],
                rate,
            ):
                raise ValueError(f"Unmatched intervention {demo}/{phase}/{rate}")
            x = training_input(row)
            xg.append(x)
            yg.append(float(branch["score"]["mark_success"]) - 0.5)
            if rate != 100:  # The nominal transition is already present.
                xf.append(x)
                yf.append(row[10] / 0.02)
    return (
        ExactGP(xf, yf, SETTINGS["f_noise_sd"]),
        ExactGP(xg, yg, SETTINGS["g_noise_sd"]),
        tuple(demos),
    )


def grasp_models(seed):
    return phase_models(seed, EXTRACT)


class GraspGPPolicy:
    """Replan from the measured state; only the first candidate command may differ from 1x."""

    def __init__(
        self,
        seed,
        *,
        horizon=None,
        g_std_scale=None,
        selection=DEFAULT_SELECTION,
        full_horizon=None,
        models=None,
        transition_margin_scale=1.0,
        g_elapsed_ticks=False,
        f_beta_scale=1.0,
    ):
        default_horizon, default_scale = default_parameters(selection)
        horizon = default_horizon if horizon is None else horizon
        g_std_scale = default_scale if g_std_scale is None else g_std_scale
        if type(horizon) is not int or horizon < 1:
            raise ValueError("The planning horizon must be a positive number of commands")
        if not np.isfinite(g_std_scale) or g_std_scale < 0:
            raise ValueError("The g standard-deviation scale must be finite and nonnegative")
        if not np.isfinite(transition_margin_scale) or transition_margin_scale < 0:
            raise ValueError("The transition margin scale must be finite and nonnegative")
        if not np.isfinite(f_beta_scale) or f_beta_scale < 0:
            raise ValueError("The transition beta scale must be finite and nonnegative")
        if selection not in ("fastest", "best_lcb", "information_gain"):
            raise ValueError(f"Unknown grasp speed selection rule: {selection}")
        self.selection = selection
        self.g_elapsed_ticks = g_elapsed_ticks
        self.full_horizon = (
            selection == "information_gain" if full_horizon is None else full_horizon
        )
        self.competitive_decisions = 0
        self.nonfastest_decisions = 0
        self.first_fast_acquisition = None
        self.horizon = horizon
        self.checked_commands = 0
        self.fast_passed_first_step = 0
        self.max_first_step_fast_lcb = None
        self.f, self.g, demos = grasp_models(seed) if models is None else models
        self.rates = np.asarray(trial.RATES)
        domain = len(self.rates) * self.horizon
        self.width = np.sqrt(
            2 * np.log(domain * np.pi**2 * (len(demos) + 1) ** 2 / (6 * SETTINGS["delta"]))
        )
        # The posterior SD of a unit SE GP is 1-Lipschitz (conditional feature distance).
        self.g_width = self.width * g_std_scale
        self.f_width = self.width * np.sqrt(f_beta_scale)
        self.transition_margin_scale = transition_margin_scale
        self.lcb_lipschitz = self.g.mean_lipschitz + self.g_width

    def information_choice(self, candidates, paths, depths, first_sd):
        """Eq. 13 up to the positive common factor sqrt(m*C_eta)."""
        f_gain = np.zeros(len(candidates))
        g_gain = np.zeros(len(candidates))
        g_weight, f_weight = acquisition_weights(
            self.g.mean_lipschitz, self.g_width, self.f_width, self.horizon
        )
        for depth in np.unique(depths[candidates]):
            group = depths[candidates] == depth
            idx = candidates[group]
            if depth == 1:
                g_gain[group] = 0.5 * np.log1p(first_sd[idx] ** 2 / self.g.noise_variance)
            else:
                g_gain[group] = self.g.path_information_gain(paths[idx, :depth])
            if f_weight:
                f_path = paths[idx, :depth]
                f_gain[group] = self.f.path_information_gain(
                    f_path[..., :-1] if self.g_elapsed_ticks else f_path
                )
        scores = g_weight * np.sqrt(g_gain) + f_weight * np.sqrt(f_gain)
        best = int(np.argmax(scores))  # ascending rates: ties prefer the slower command
        picked = candidates[best]
        self.competitive_decisions += int(len(candidates) > 1)
        self.nonfastest_decisions += int(picked != candidates[-1])
        if self.rates[picked] > 100 and self.first_fast_acquisition is None:
            self.first_fast_acquisition = dict(
                rates=self.rates[candidates].tolist(),
                depths=depths[candidates].tolist(),
                f_gain=f_gain.tolist() if f_weight else None,
                g_gain=g_gain.tolist(),
                f_weight=float(f_weight),
                g_weight=float(g_weight),
                scores=scores.tolist(),
                selected=int(self.rates[picked]),
            )
        return float(self.rates[picked]) / 100.0

    def reset(self, env, monitor, demo, close, length):
        self.monitor = monitor
        self.velocity = 0.0

    def select(self, obs):
        self.start = self.monitor.contact.gripper_distance / 0.1
        return self.choose(obs, self.start, self.velocity, self.monitor.contact.grasped)

    def observe(self, obs, speed, xyz, frame, tick):
        elapsed = (tick - obs["tick"]) * CONTROL_MS / 1000.0
        self.velocity = (self.monitor.contact.gripper_distance / 0.1 - self.start) * 0.2 / elapsed

    def choose(self, obs, measured, drift, grasped):
        rates = self.rates
        frame = np.full(len(rates), round(obs["pos"] * 100), dtype=np.int64)
        end = obs["end"] * 100
        distance = np.full(len(rates), measured, dtype=float)
        velocity = np.full(len(rates), drift, dtype=float)
        err_d = np.zeros(len(rates))
        err_v = np.zeros(len(rates))
        feasible = np.ones(len(rates), dtype=bool)
        depths = np.zeros(len(rates), dtype=int)
        use_info = self.selection == "information_gain"
        paths = None
        first_sd = np.zeros(len(rates))
        first_lcb = np.full(len(rates), -np.inf)
        holds = plan_control_ticks(obs["tick"], PERIOD, self.horizon)
        for step, hold in enumerate(holds):
            ids = np.flatnonzero(feasible & (frame < end))
            if not ids.size:
                break
            action = rates[ids] if step == 0 else np.full(len(ids), 100)
            duration = np.minimum(hold, (end - frame[ids] + action - 1) // action)
            x = inputs(
                distance[ids],
                velocity[ids],
                grasped,
                frame[ids] / 100.0,
                obs["end"],
                obs["length"],
                action,
                hold,
            )
            radius = np.hypot(err_d[ids], err_v[ids])
            gx = x
            if self.g_elapsed_ticks:
                elapsed = obs["tick"] - obs["first_close_tick"] + sum(holds[:step])
                gx = with_elapsed_ticks(x, elapsed)
            mean, sd = self.g.predict(gx)
            if use_info:
                if paths is None:
                    paths = np.empty((len(rates), self.horizon, gx.shape[1]))
                paths[ids, step] = gx
            lower = mean - self.g_width * sd
            safe = lower >= self.lcb_lipschitz * radius
            if step == 0:
                first_lcb[ids] = lower
                first_sd[ids] = sd
                fast_lcb = float(np.max(lower[action > 100]))
                self.checked_commands += 1
                self.fast_passed_first_step += int(fast_lcb >= 0.0)
                if self.max_first_step_fast_lcb is None or fast_lcb > self.max_first_step_fast_lcb:
                    self.max_first_step_fast_lcb = fast_lcb
            feasible[ids[~safe]] = False
            depths[ids[safe]] += 1
            if not safe.any() or step + 1 == self.horizon:
                continue
            ids, duration, action = ids[safe], duration[safe], action[safe]
            frame[ids] = np.minimum(end, frame[ids] + action * duration)
            moving = frame[ids] < end
            if not moving.any():
                continue
            ids, duration = ids[moving], duration[moving]
            after, sigma = self.f.predict(x[safe][moving])
            after = np.maximum(0.0, after)
            next_error = (
                SETTINGS["transition_lipschitz"] * radius[safe][moving]
                + self.transition_margin_scale * self.f_width * sigma
            )
            # Differencing two normalized distance samples gives normalized velocity.
            velocity[ids] = 4.0 * (after - distance[ids]) / duration
            err_v[ids] = 4.0 * (next_error + err_d[ids]) / duration
            distance[ids], err_d[ids] = after, next_error
        if self.full_horizon:
            feasible &= depths == self.horizon
        if use_info:
            candidates = np.flatnonzero(feasible & (depths > 0))
            if not len(candidates) or self.rates[candidates[-1]] == 100:
                return 1.0
            return self.information_choice(candidates, paths, depths, first_sd)
        if self.selection == "best_lcb":
            # Compare the current-command scores, after checking both rollout steps.
            # The nominal score remains the reference even if its rollout is infeasible.
            improved = np.flatnonzero(feasible & (rates > 100) & (first_lcb > first_lcb[0]))
            if not improved.size:
                return 1.0
            return float(rates[improved[np.argmax(first_lcb[improved])]]) / 100.0
        allowed = rates[feasible]
        return float(allowed[-1]) / 100.0 if allowed.size else 1.0
