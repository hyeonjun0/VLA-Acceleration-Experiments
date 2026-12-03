"""Finger-force intervals from encoders, actuator torque and known geometry.

Near a gripper stop, internal stop reaction contaminates the finger equation.
For a single externally contacting finger, arm equations still identify that
finger's force projection. Interval width propagates known arm friction bounds.
MuJoCo contact forces and constraint-solver multipliers are never inputs.
"""

import numpy as np

POSITION_ERROR_M = 1e-6
TORQUE_ERROR_NM = 1e-5
SCALE = np.array([1.0, 1.0, 1.0, 0.1, 0.1, 0.1])


def stop_activity(before, after, ranges, margins, limited):
    lower_distance = np.minimum(before, after) - ranges[:, 0]
    upper_distance = ranges[:, 1] - np.maximum(before, after)
    lower = limited & (lower_distance <= margins + POSITION_ERROR_M)
    upper = limited & (upper_distance <= margins + POSITION_ERROR_M)
    return lower, upper


def projected_interval(jacobian, residual, torque_error, excluded, projection):
    keep = ~np.asarray(excluded, bool)
    matrix = jacobian.T[keep] * SCALE
    if len(matrix) < 6:
        return None
    left, singular, right = np.linalg.svd(matrix, full_matrices=False)
    if not np.isfinite(singular).all() or singular[-1] < 0.002:
        return None
    inverse = (right.T / singular) @ left.T
    coefficients = (projection * SCALE) @ inverse
    center = float(coefficients @ residual[keep])
    radius = float(np.abs(coefficients) @ torque_error[keep])
    return center - radius, center + radius


def only_target_finger(sensor):
    """Require all external arm contacts to belong to one target finger."""
    if not hasattr(sensor, "_observer_arm_geoms"):
        first_joint = sensor.m.dof_jntid[sensor.arm[0]]
        first_body = int(sensor.m.jnt_bodyid[first_joint])
        sensor._observer_arm_geoms = {
            index
            for index in range(sensor.m.ngeom)
            if sensor.is_child(int(sensor.m.geom_bodyid[index]), first_body)
        }
    selected = set()
    arm = sensor._observer_arm_geoms
    for contact in sensor.d.contact:
        if contact.dist > 0.002:
            continue
        first, second = int(contact.geom1), int(contact.geom2)
        if first not in arm and second not in arm:
            continue
        if first in arm and second in arm:
            return None
        hand, target = (first, second) if first in arm else (second, first)
        finger = next((i for i, geoms in enumerate(sensor.fgeom) if hand in geoms), None)
        if finger is None or target not in sensor.target_geoms:
            return None
        selected.add(finger)
    return next(iter(selected)) if len(selected) == 1 else None


def intervals(sensor, before, finger_estimate):
    position, velocity, mass, known, jacobian = before[:5]
    joints = sensor.m.dof_jntid[sensor.fingers]
    lower, upper = stop_activity(
        position[sensor.flocal],
        sensor.d.qpos[sensor.fq],
        sensor.frange,
        sensor.m.jnt_margin[joints],
        sensor.m.jnt_limited[joints].astype(bool),
    )
    usable = ~(lower | upper)
    low = finger_estimate - sensor.friction
    high = finger_estimate + sensor.friction
    provenance = usable.astype(int)

    finger = only_target_finger(sensor) if np.any(~usable) else None
    if finger is not None and not usable[finger] and lower[finger] != upper[finger]:
        effective = mass.copy()
        effective[np.arange(len(sensor.arm)), sensor.dyn.local] += sensor.dt * sensor.dyn.damping
        after_velocity = sensor.d.qvel[sensor.dyn.vidx]
        residual = (
            effective @ ((after_velocity - velocity) / sensor.dt)
            + known
            - sensor.d.qfrc_actuator[sensor.arm]
        )
        joint = int(joints[finger])
        axis = sensor.dyn.data.xaxis[joint]
        rotation = sensor.dyn.data.site_xmat[sensor.site].reshape(3, 3)
        sign = 1.0 if finger == 0 else -1.0
        projection = np.r_[sign * (rotation.T @ axis), np.zeros(3)]
        bounds = projected_interval(
            jacobian,
            residual,
            sensor.dyn.friction + TORQUE_ERROR_NM,
            sensor.dyn.limit_rows(position),
            projection,
        )
        if bounds is not None:
            wrist_low, wrist_high = bounds
            # Unilateral stop reaction has a known sign in the finger equation.
            reaction_sign = sign * (1.0 if lower[finger] else -1.0)
            if reaction_sign > 0:
                new_low, new_high = wrist_low, min(high[finger], wrist_high)
            else:
                new_low, new_high = max(low[finger], wrist_low), wrist_high
            if np.isfinite([new_low, new_high]).all() and new_low <= new_high:
                low[finger], high[finger] = new_low, new_high
                usable[finger] = True
                provenance[finger] = 2
    return low, high, usable, provenance, lower, upper
