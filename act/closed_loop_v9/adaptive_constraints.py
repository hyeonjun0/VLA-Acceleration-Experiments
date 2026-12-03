"""Causal contact-state switching; continuous-time allocation uses these margins."""

import copy
import numpy as np


class ContactModes:
    def __init__(self, profile, dt=0.002, dwell=0.020):
        self.profile = profile
        self.dt = dt
        self.dwell = dwell
        self.mode = "Free"
        self.required = np.zeros(2, bool)
        self.age = np.zeros(2)
        self.contact_age = 0.0
        self.ever_contact = False
        self.qualified_remaining = np.zeros(2)
        self.recontact_age = 0.0
        self.support_history = []

    def update(self, row, cal):
        previous = self.mode
        old_required = self.required.copy()
        handover = False
        contact = bool(row["contact"])
        self.ever_contact |= contact
        associated = np.asarray(row["pair_associated"], bool) & np.asarray(
            row["finger_usable"], bool
        )
        usable_force = associated & (np.asarray(row["finger_lo"]) >= cal["fmin"] + 1.0)
        support = float(max(0.0, np.max(np.where(associated, np.asarray(row["finger_lo"]), 0.0))))
        self.support_history = (self.support_history + [support])[-max(1, round(0.010 / self.dt)) :]
        support_mean = float(np.mean(self.support_history))
        self.contact_age = self.contact_age + self.dt if contact else 0.0
        self.age = np.where(contact & usable_force, self.age + self.dt, 0.0)
        if not hasattr(self, "qualified_remaining"):
            self.qualified_remaining = np.zeros(2)
        matured = self.age + 1e-12 >= self.dwell
        renewing = contact & usable_force & ((self.qualified_remaining > 0) | matured)
        self.qualified_remaining = np.where(
            renewing, 0.1, np.maximum(0.0, self.qualified_remaining - self.dt)
        )
        release = self.profile != "upper_only" and not row["closing"]
        if release:
            self.required[:] = False
            self.age[:] = 0.0
            self.qualified_remaining[:] = 0.0
            self.recontact_age = 0.0
            self.mode = "Release" if contact else "Free"
        elif self.required.any():
            # Fixture manipulation requires a supported target contact, not a
            # permanently fixed finger identity. Never transfer to an unverified
            # contact, nor erase a grasp requirement merely because force fell.
            if self.profile == "observed_finger_set":
                retained = associated & (np.asarray(row["finger_lo"]) >= cal["fmin"])
                ready = contact & usable_force & (self.qualified_remaining > 0)
                if not np.all(retained[self.required]) and ready.any():
                    candidates = np.flatnonzero(ready)
                    chosen = candidates[np.argmax(np.asarray(row["finger_lo"])[candidates])]
                    self.required[:] = False
                    self.required[chosen] = True
                    handover = True
            held = (
                contact
                and np.all(associated[self.required])
                and np.all(np.asarray(row["finger_lo"])[self.required] >= cal["fmin"])
            )
            self.recontact_age = 0.0 if held else self.recontact_age + self.dt
            # Only fixture manipulation admits a bounded separation/recontact
            # transition. Keep required identity and cap speed; never erase loss.
            recontact = (
                self.profile == "observed_finger_set"
                and contact
                and self.recontact_age <= cal.get("recontact_duration_s", 0.004) + 1e-12
                and row["distance"] <= 0.00005
                and len(self.support_history) >= round(0.010 / self.dt)
                and support_mean >= cal["fmin"]
            )
            self.mode = "Stable" if held else ("Recontact" if recontact else "Loss")
        elif contact:
            ready = self.age + 1e-12 >= self.dwell
            if self.profile == "both_finger_hold" and ready.all():
                self.required[:] = True
            if self.profile == "observed_finger_set" and ready.any():
                candidates = np.flatnonzero(ready)
                chosen = candidates[np.argmax(np.asarray(row["finger_lo"])[candidates])]
                self.required[:] = False
                self.required[chosen] = True
            stable = self.required.any() or (
                self.profile == "upper_only" and self.contact_age + 1e-12 >= self.dwell
            )
            self.mode = "Stable" if stable else "Establish"
        else:
            self.mode = "Free"
        if contact and not row["observable"] and not associated.any():
            self.mode = "Unknown"
        row = dict(
            row,
            adaptive_mode=self.mode,
            required_fingers=self.required.copy(),
            mode_changed=self.mode != previous or not np.array_equal(self.required, old_required),
            contact_handover=handover,
            contact_set_changed=not np.array_equal(self.required, old_required),
            fixture_recontact_age_s=self.recontact_age,
            fixture_support_mean_10ms_N=support_mean,
            previous_adaptive_mode=previous,
            contact_constraints_active=self.mode != "Free",
        )
        return row

    def snapshot(self):
        return copy.deepcopy(vars(self))

    def restore(self, state):
        self.__dict__.clear()
        self.__dict__.update(copy.deepcopy(state))


def margins(row, cal, planning=False):
    """Nonnegative means feasible. No contact truth fields are read here."""
    arrays = ["arm_q", "arm_v", "arm_a", "actuator", "finger_lo", "finger_hi"]
    scalars = ["speed", "net_force_est_N"]
    if any(not np.isfinite(np.asarray(row[k])).all() for k in arrays + scalars):
        return {"nonfinite": -1.0}
    out = dynamics_margins(row, cal)
    out["free_speed"] = float(1 - row["speed"] / cal["free_speed"])
    mode = row["adaptive_mode"]
    # Impact/approach limits concern closing the hand-target gap, not tangential
    # travel or moving away. Free-space speed still has its own total-speed cap.
    normal = cal.get("approach_metric") == "causal_gap_closing_speed"
    closing = float(row["normal_closing_speed"]) if normal else row["speed"]
    if mode in ["Establish", "Unknown", "Loss", "Recontact"]:
        cap = (
            cal.get("recontact_speed", cal["touch_speed"])
            if mode == "Recontact"
            else cal["touch_speed"]
        ) * (0.8 if planning and mode == "Recontact" else 1.0)
        entry_speed = closing if normal and mode in ["Establish", "Unknown"] else row["speed"]
        out["contact_entry_speed"] = float(1 - entry_speed / cap)
    elif mode == "Free" and cal.get("anticipatory_approach", True):
        distance = max(0.0, row["distance"] - 0.01 - closing * 0.004)
        cap = min(cal["free_speed"], np.sqrt(cal["touch_speed"] ** 2 + 2.0 * distance))
        out["approach_speed"] = float(1 - closing / cap)
    # Keep the upper guard active before the hysteretic contact detector switches.
    # Otherwise a large load can already exist when the constraint turns on.
    if row["contact_constraints_active"] or cal.get("force_upper_always_active", False):
        out["estimated_net_force_upper"] = float(
            1 - row["net_force_est_N"] / cal["net_force_upper_N"]
        )
    if row["contact_constraints_active"]:
        selected = np.asarray(row["pair_associated"], bool) & np.asarray(row["finger_usable"], bool)
        if selected.any():
            out["finger_force_upper"] = float(
                np.min(1 - np.asarray(row["finger_hi"])[selected] / cal["fmax"])
            )
    required = np.asarray(row["required_fingers"], bool)
    if required.any() and mode == "Recontact":
        out["recontact_mean_force_lower"] = float(
            row["fixture_support_mean_10ms_N"] / cal["fmin"] - 1
        )
        out["recontact_duration"] = float(
            1 - row["fixture_recontact_age_s"] / cal.get("recontact_duration_s", 0.004)
        )
        out["recontact_distance"] = float(1 - max(0.0, row["distance"]) / 0.00005)
    elif required.any():
        out["required_pair_observable"] = (
            0.0
            if np.all(
                (np.asarray(row["finger_usable"]) & np.asarray(row["pair_associated"]))[required]
            )
            else -1.0
        )
        out["force_lower"] = float(np.min(np.asarray(row["finger_lo"])[required] / cal["fmin"] - 1))
        out["force_upper"] = float(np.min(1 - np.asarray(row["finger_hi"])[required] / cal["fmax"]))
    return out


def dynamics_margins(row, cal):
    if any(
        not np.isfinite(np.asarray(row[k])).all() for k in ["arm_q", "arm_v", "arm_a", "actuator"]
    ):
        return {"nonfinite": -1.0}
    ranges = np.asarray(cal["joint_ranges"])
    q = np.asarray(row["arm_q"])
    tol = cal["position_tolerance"]
    out = {
        "joint_position": float(min(np.min(q - ranges[:, 0] + tol), np.min(ranges[:, 1] + tol - q)))
    }
    for label, key, cap in [
        ("joint_velocity", "arm_v", "velocity_caps"),
        ("joint_acceleration", "arm_a", "acceleration_caps"),
        ("torque", "actuator", "torque_caps"),
    ]:
        out[label] = float(np.min(1 - np.abs(row[key]) / np.asarray(cal[cap])))
    return out
