# =============================================================================
# Module: robust_scheduling.robocasa_timing
# Purpose: Validate integer durations and override decoded native controller goals
# =============================================================================
import numpy as np
import xml.etree.ElementTree as ET


def duration_ticks(native_ticks, factor):
    """
    Round a duration scale to a positive integer physics hold.

    Parameters:
        native_ticks: Positive native command duration.
        factor: Positive requested duration multiplier.
    Returns:
        At least one physics tick, preventing an all-zero execution.
    """
    if native_ticks < 1 or not np.isfinite(factor) or factor <= 0:
        raise ValueError("Durations must be positive and finite")
    return max(1, int(np.floor(native_ticks * factor + 0.5)))


class GoalReplay:
    def __init__(self, native):
        """
        Attach a target override after the native command decoder.

        Parameters:
            native: A fresh RoboSuite environment.
        Returns:
            None.
        """
        self.native = native
        self.current = None
        self.hold_existing_goal = False
        self.original = native.robots[0].composite_controller.set_goal
        # Interpolation would require additional internal-state replay support.
        for controller in native.robots[0].part_controllers.values():
            for name in ("interpolator", "interpolator_pos", "interpolator_ori"):
                if getattr(controller, name, None) is not None:
                    raise ValueError("Interpolated controllers are not supported")
        native.robots[0].composite_controller.set_goal = self.set_goal

    def set_goal(self, action):
        """
        Retain native gripper/mode bookkeeping and then install frozen targets.

        Parameters:
            action: The archived composite action, decoded exactly once.
        Returns:
            None.
        """
        if self.hold_existing_goal:
            return
        self.original(action)
        # Timing changes must not re-anchor arm or torso deltas to achieved state.
        for name, fields in self.current.items():
            controller = self.native.robots[0].part_controllers[name]
            for key, value in fields.items():
                setattr(controller, key, np.asarray(value).copy())

    def close(self):
        """
        Restore the original method at the end of an independent replay.

        Parameters:
            None.
        Returns:
            None.
        """
        self.native.robots[0].composite_controller.set_goal = self.original


def canonical_scene_xml(source):
    """
    Normalize only redundant OBJ MIME declarations emitted by MuJoCo's asset cache.

    Parameters:
        source: Compiled scene XML text.
    Returns:
        XML with equivalent explicit and inferred OBJ content types normalized.
    """
    root = ET.fromstring(source)
    for element in root.iter("mesh"):
        if element.get("file", "").lower().endswith(".obj"):
            if element.get("content_type") == "model/obj":
                del element.attrib["content_type"]
    return ET.tostring(root, encoding="unicode")


def balanced_holds(count, total_ticks):
    """
    Distribute an integer time budget uniformly without skipping commands.

    Parameters:
        count: Number of frozen command targets.
        total_ticks: Positive total budget, at least one tick per target.
    Returns:
        Integer holds differing by at most one tick and summing exactly.
    """
    if count < 1 or total_ticks < count:
        raise ValueError("Insufficient positive-duration budget")
    boundaries = [(index * total_ticks) // count for index in range(count + 1)]
    return [right - left for left, right in zip(boundaries, boundaries[1:])]


def protected_uniform_holds(count, total_ticks, protected_indices, native_ticks):
    """
    Match total duration while preserving identical event and final-target holds.

    Parameters:
        count: Number of commands.
        total_ticks: Exact contact-aware schedule budget.
        protected_indices: Gripper/mode transitions and the final command.
        native_ticks: Common duration of protected commands.
    Returns:
        Uniform free-command holds with the required protected durations.
    """
    protected = set(protected_indices)
    if any(index < 0 or index >= count for index in protected):
        raise ValueError("Protected command index is invalid")
    free = [index for index in range(count) if index not in protected]
    remaining = total_ticks - native_ticks * len(protected)
    if not free:
        if remaining != 0:
            raise ValueError("Fully protected schedule has a different budget")
        return [native_ticks] * count
    allocated = balanced_holds(len(free), remaining)
    result = [native_ticks] * count
    for index, duration in zip(free, allocated):
        result[index] = duration
    return result
