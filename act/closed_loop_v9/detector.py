"""Causal joint residual -> equivalent end-effector wrench -> contact event.

Estimator inputs contain robot encoders and measured actuator torque only.
Contact solver fields are used in the separate collector's evaluation labels.
"""

import time
import numpy as np

LENGTH = 0.1
DAMPING = 0.002


def reconstruct(
    mass,
    bias_minus_passive,
    damping,
    velocity_before,
    velocity_after,
    applied_arm_torque,
    arm_local,
    jacobian,
    dt,
    friction=None,
    excluded_rows=None,
):
    """Estimate the just-completed interval, available only at its end.

    mass is the arm-row / robot-column mass block. Euler joint damping is
    implicit; use (M + dt*D) dv/dt. Noncontact constraint friction is modeled
    from the known joint friction bound and velocity, never from efc forces.
    jacobian is 6 x 7, in end-effector axes about its origin.
    """
    effective = mass.copy()
    effective[np.arange(len(arm_local)), arm_local] += dt * damping
    residual = (
        effective @ ((velocity_after - velocity_before) / dt)
        + bias_minus_passive
        - applied_arm_torque
    )
    if friction is not None:
        residual += friction * np.tanh(velocity_before[arm_local] / 0.01)
    scale = np.array([1.0, 1.0, 1.0, LENGTH, LENGTH, LENGTH])
    keep = (
        np.ones(len(residual), dtype=bool)
        if excluded_rows is None
        else ~np.asarray(excluded_rows, bool)
    )
    # A joint at its known position limit may have an unknown internal reaction.
    # Project out that torque equation, equivalently fit a free nuisance torque
    # at this joint. Neither contact truth nor constraint forces are consulted.
    matrix = (jacobian.T * scale[None, :])[keep]
    u, singular, vt = np.linalg.svd(matrix, full_matrices=False)
    z = vt.T @ ((singular / (singular**2 + DAMPING**2)) * (u.T @ residual[keep]))
    wrench = z * scale
    unexplained = residual - jacobian.T @ wrench
    return dict(
        torque=residual,
        wrench=wrench,
        force_equivalent=float(np.linalg.norm(z)),
        singular_min=float(singular[-1]) if len(singular) else 0.0,
        observable=bool(len(singular) == 6 and singular[-1] >= DAMPING),
        unexplained=float(np.linalg.norm(unexplained[keep])),
    )


class RobotDynamics:
    """Use an isolated model-data state; never forward a contact solve."""

    def __init__(self, model, arm_indices, site):
        import mujoco

        self.mj = mujoco
        self.model = model
        self.data = mujoco.MjData(model)
        joints = sorted(set(int(j) for j in model.actuator_trnid[:, 0]))
        if any(model.jnt_type[j] not in (2, 3) for j in joints):
            raise ValueError("Pilot supports scalar actuated robot joints only")
        if int(model.opt.integrator) != 0:
            raise ValueError("This adapter is specifically for native Euler integration")
        self.qidx = np.array([model.jnt_qposadr[j] for j in joints])
        self.vidx = np.array([model.jnt_dofadr[j] for j in joints])
        self.arm = np.asarray(arm_indices, int)
        self.site = int(site)
        self.local = np.array([list(self.vidx).index(v) for v in self.arm])
        self.mass = np.zeros((model.nv, model.nv))
        self.jp = np.zeros((3, model.nv))
        self.jr = np.zeros_like(self.jp)
        disabled = int(model.opt.disableflags) & int(mujoco.mjtDisableBit.mjDSBL_EULERDAMP)
        self.damping = np.zeros(len(self.arm)) if disabled else model.dof_damping[self.arm].copy()
        self.friction = model.dof_frictionloss[self.arm].copy()
        arm_joints = model.dof_jntid[self.arm]
        self.arm_ranges = model.jnt_range[arm_joints].copy()
        self.arm_limited = model.jnt_limited[arm_joints].astype(bool)
        self.limit_margin = model.jnt_margin[arm_joints] + 0.02
        self.environment = np.array([i for i in range(model.nv) if i not in self.vidx], int)

    def limit_rows(self, q):
        arm_q = q[self.local]
        distance = np.minimum(arm_q - self.arm_ranges[:, 0], self.arm_ranges[:, 1] - arm_q)
        return self.arm_limited & (distance <= self.limit_margin)

    def terms(self, q, velocity):
        """Known rigid-body terms from robot state; other DOFs stay at defaults."""
        m, d, mj = self.model, self.data, self.mj
        d.qpos[:] = m.qpos0
        d.qvel[:] = 0
        d.qpos[self.qidx] = q
        d.qvel[self.vidx] = velocity
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        mj.mj_crb(m, d)
        mj.mj_comVel(m, d)
        mj.mj_rne(m, d, 0, d.qfrc_bias)
        mj.mj_passive(m, d)
        # MuJoCo 3.3.1 API; unlike later versions, fullM takes compressed qM.
        mj.mj_fullM(m, self.mass, d.qM)
        mj.mj_jacSite(m, d, self.jp, self.jr, self.site)
        rotation = d.site_xmat[self.site].reshape(3, 3)
        jac = np.vstack([rotation.T @ self.jp[:, self.arm], rotation.T @ self.jr[:, self.arm]])
        coupling = float(np.max(np.abs(self.mass[np.ix_(self.arm, self.environment)]), initial=0))
        if coupling > 1e-10:
            raise ValueError("Unmeasured environment inertia couples to arm")
        return (
            self.mass[np.ix_(self.arm, self.vidx)].copy(),
            (d.qfrc_bias - d.qfrc_passive)[self.arm].copy(),
            jac,
        )


class ContactDetector:
    """One-sample inference API. contact=None denotes UNKNOWN, never 'free'."""

    def __init__(self, on, dt=0.002, lowpass_seconds=0.01, on_ticks=3, off_ticks=5, offset=None):
        self.on = on
        self.alpha = 1 - np.exp(-dt / lowpass_seconds)
        self.on_ticks = on_ticks
        self.off_ticks = off_ticks
        self.offset = np.zeros(6) if offset is None else np.asarray(offset)
        self.state = False
        self.high = self.low = 0
        self.filtered = np.zeros(6)
        self.scale = np.array([1, 1, 1, 1 / LENGTH, 1 / LENGTH, 1 / LENGTH])

    def update(self, wrench, observable=True):
        if not observable:
            self.filtered = np.zeros(6)
            self.state = False
            self.high = self.low = 0
            return dict(contact=None, score=float("nan"))
        self.filtered = (1 - self.alpha) * self.filtered + self.alpha * (wrench - self.offset)
        score = float(np.linalg.norm(self.filtered * self.scale))
        self.high = self.high + 1 if score >= self.on else 0
        self.low = self.low + 1 if score < 0.6 * self.on else 0
        if not self.state and self.high >= self.on_ticks:
            self.state = True
            self.low = 0
        elif self.state and self.low >= self.off_ticks:
            self.state = False
            self.high = 0
        return dict(contact=self.state, score=score)


def detect(wrenches, on, dt=0.002, lowpass_seconds=0.01, on_ticks=3, off_ticks=5, valid=None):
    """Evaluate a time-ordered stream; unknowns are not positive predictions."""
    observer = ContactDetector(on, dt, lowpass_seconds, on_ticks, off_ticks)
    if valid is None:
        valid = np.ones(len(wrenches), bool)
    results = [observer.update(w, ok) for w, ok in zip(wrenches, valid)]
    return np.asarray([r["contact"] is True for r in results], bool), np.asarray(
        [r["score"] for r in results]
    )
