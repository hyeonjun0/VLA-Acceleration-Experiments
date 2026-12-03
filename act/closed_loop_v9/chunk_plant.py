"""Live current-chunk execution with 2 ms contact-triggered interruption.

Only the current policy chunk is installed. Future policy calls are outside the
plant and outside all preview branches. No recorded reference is loaded here.
"""

from pathlib import Path
import sys, copy, math
import numpy as np

ROOT = Path(__file__).resolve().parent
LEGACY = ROOT / "reference"
for p in [LEGACY, ROOT]:
    sys.path.insert(0, str(p))
import sensor_reference
from online_plant import Plant
from common import goals
from replay import bits
from timing import action_vector, sample_goals
from adaptive_constraints import ContactModes, margins
from repairs import hold_reference
from causality import command_tick, source_pair
from render_cleanup import install as install_render_cleanup

install_render_cleanup()


def bridge_reference(start, target, weight, rate):
    """Causal extra entry segment; preserve the already-applied start velocity."""
    scaled, _, _ = sample_goals([target, target], 0.0, 1, rate)
    blended, _, _ = sample_goals([start, scaled], weight, 1, 1.0)
    return blended


class ChunkPlant(Plant):
    def __init__(self, scene, task, seed, hz, cal):
        super().__init__(scene, task, seed, hz, cal)
        if Path(sensor_reference.__file__).resolve() != ROOT / "sensor_reference.py":
            raise RuntimeError("Wrong force observer imported")
        self.cal = copy.deepcopy(cal)
        self.sensor.cal = self.cal
        self.contact_modes = ContactModes(self.sensor.profile)
        self.live = dict(
            tick=0,
            next_regular=0,
            phase=0.0,
            chunk_id=-1,
            chunk=None,
            deadline=0,
            si=-1,
            new_chunk=False,
            current=None,
            forecast=None,
            held=None,
            vec=None,
            last_bits=None,
            success=False,
            command_count=0,
            event_command_count=0,
            max_source_index=-1,
            sensor_action=None,
            entry_bridge=False,
            bridge_start=None,
        )
        from visual_repairs import repair_shininess

        self.visual_material_repairs = repair_shininess(self.m)
        self.mode_events = []
        self.images = {
            name: o for name, o in self.n._observables.items() if name.endswith("_image")
        }
        for o in self.images.values():
            o.set_enabled(False)

    def observe(self):
        from camera_capture import capture_named_cameras

        self.obs, audit = capture_named_cameras(self)
        if not hasattr(self, "camera_audit"):
            self.camera_audit = []
        self.camera_audit.append(dict(tick=self.live["tick"], cameras=audit))
        return self.obs

    def put_live_chunk(self, actions, chunk_id, deadline):
        if not actions or deadline <= self.live["tick"]:
            raise ValueError("Invalid current chunk")
        if any(not np.isfinite(v).all() for a in actions for v in a.values()):
            raise ValueError("Nonfinite policy output")
        self.live.update(
            chunk=copy.deepcopy(actions),
            chunk_id=int(chunk_id),
            deadline=int(deadline),
            phase=0.0,
            si=-1,
            new_chunk=True,
            max_source_index=-1,
            entry_bridge=False,
            bridge_start=None,
        )

    def enable_entry_bridge(self):
        if self.live["phase"] > 1e-10 or self.live["si"] != -1 or self.live["entry_bridge"]:
            raise ValueError("Entry bridge is allowed only before executing a new chunk")
        self.live["entry_bridge"] = True
        self.live["bridge_start"] = copy.deepcopy(
            self.live["held"] if self.live["held"] is not None else goals(self.n)
        )

    def snapshot(self):
        result = super().snapshot()
        result.update(live=copy.deepcopy(self.live), contact_modes=self.contact_modes.snapshot())
        return result

    def restore(self, state):
        super().restore(state)
        self.live = copy.deepcopy(state["live"])
        self.contact_modes.restore(state["contact_modes"])

    def window(self, h, ticks, record=False, interrupt=False, enforce=True):
        if h is not None and (not np.isfinite(h) or h <= 0):
            raise ValueError("Invalid duration")
        c = self.live
        if c["chunk"] is None:
            raise RuntimeError("No current policy chunk")
        ticks = min(int(ticks), c["deadline"] - c["tick"])
        rate = 0.0 if h is None else 0.05 / h
        rows = []
        states = []
        minimum = {}
        event = False
        stop = "window_end"
        maximum_index = -1
        for _ in range(ticks):
            c = self.live
            if c["phase"] >= len(c["chunk"]) + int(c["entry_bridge"]) - 1e-10:
                stop = "chunk_exhausted"
                break
            source_phase = max(0.0, c["phase"] - int(c["entry_bridge"]))
            index, next_index = source_pair(source_phase, len(c["chunk"]))
            self.n.sim.step1()
            holding = h is None
            source_due = not holding and index != c["si"]
            if source_due:
                if index != c["si"] + 1:
                    raise RuntimeError("Source knot skipped")
                if c["current"] is not None and not c["new_chunk"]:
                    for part, fields in c["current"].items():
                        for key, value in fields.items():
                            setattr(
                                self.hook.cc.part_controllers[part], key, np.asarray(value).copy()
                            )
                c["current"], c["forecast"] = self.decoder.decode(
                    c["chunk"][index], c["chunk"][next_index]
                )
                c["si"] = index
                c["new_chunk"] = False
                maximum_index = max(maximum_index, next_index)
                c["max_source_index"] = max(c["max_source_index"], next_index)
            regular = c["tick"] >= command_tick(c["next_regular"], self.hz)
            if regular:
                while c["tick"] >= command_tick(c["next_regular"], self.hz):
                    c["next_regular"] += 1
            b = (
                c["last_bits"]
                if holding and c["last_bits"] is not None
                else bits(c["chunk"][index])
            )
            bit_changed = b != c["last_bits"]
            changed = "last_duration" not in c or c["last_duration"] != h
            due = regular or changed or bit_changed or c["held"] is None
            if due:
                if holding:
                    c["held"] = hold_reference(c["held"], goals(self.n))
                elif c["entry_bridge"] and c["phase"] < 1.0:
                    c["held"] = bridge_reference(c["bridge_start"], c["current"], c["phase"], rate)
                else:
                    fraction = max(0.0, min(1.0, source_phase - index))
                    c["held"], _, _ = sample_goals([c["current"], c["forecast"]], fraction, 1, rate)
                c["vec"] = action_vector(self.w, c["chunk"][index])
                c["last_duration"] = h
                c["command_count"] += 1
                if not regular:
                    c["event_command_count"] += 1
                if record:
                    self.commands.append(
                        dict(
                            tick=c["tick"],
                            chunk_id=c["chunk_id"],
                            source_index=index,
                            phase=c["phase"],
                            h_seconds=h,
                            effective_rate=rate,
                            regular=regular,
                        )
                    )
            if not holding:
                for part, fields in c["current"].items():
                    if "gripper" in part:
                        c["held"][part] = {k: np.asarray(v).copy() for k, v in fields.items()}
            self.hook.mode = b[1]
            self.hook.current = c["held"]
            self.hook.set_goal(c["vec"])
            self.n._pre_action(c["vec"].copy(), policy_step=due or source_due)
            before = self.sensor.before()
            self.n.sim.step2()
            if not holding:
                c["sensor_action"] = copy.deepcopy(c["chunk"][index])
            sensed_action = c["sensor_action"]
            if sensed_action is None:
                sensed_action = dict(c["chunk"][index])
                sensed_action["action.gripper_close"] = np.array(0.0)
            row = self.contact_modes.update(
                self.sensor.sample(before, sensed_action, truth=record), self.cal
            )
            row.update(
                chunk_id=c["chunk_id"],
                phase=c["phase"],
                source_index=index,
                source_phase=source_phase,
                entry_bridge_active=bool(c["entry_bridge"] and c["phase"] < 1.0),
                available_chunk_length=len(c["chunk"]),
                chunk_deadline_tick=c["deadline"],
                h_seconds=np.nan if h is None else h,
                effective_rate=rate,
                hold=holding,
            )
            mm = margins(row, self.cal, planning=False)
            for key, value in mm.items():
                minimum[key] = min(minimum.get(key, float("inf")), value)
            row["constraint_violation"] = any(v < -1e-9 for v in mm.values())
            self.n._update_observables()
            c["tick"] += 1
            c["last_bits"] = b
            if h is not None:
                c["phase"] = min(
                    float(len(c["chunk"]) + int(c["entry_bridge"])), c["phase"] + self.dt / h
                )
            # Snapshot traces at the same pre-post_action point as native audit.
            trace_q = self.d.qpos.copy() if record else None
            trace_v = self.d.qvel.copy() if record else None
            if c["tick"] % 25 == 0:
                self.n.timestep += 1
                self.n.cur_time = float(self.d.time)
                self.n._post_action(c["vec"])
                if record:
                    c["success"] = bool(self.n._check_success())
            rows.append(row)
            states.append(np.r_[self.d.qpos.copy(), self.d.qvel.copy()])
            if record:
                self.rows.append(row)
                self.qpos.append(trace_q)
                self.qvel.append(trace_v)
                if row["mode_changed"]:
                    self.mode_events.append(
                        dict(
                            tick=c["tick"],
                            chunk_id=c["chunk_id"],
                            phase=c["phase"],
                            previous=row["previous_adaptive_mode"],
                            mode=row["adaptive_mode"],
                            time_s=c["tick"] * self.dt,
                        )
                    )
            if record and c["success"]:
                stop = "success"
                break
            if row["constraint_violation"] and enforce:
                stop = "constraint_violation"
                break
            if row["mode_changed"] and interrupt:
                event = True
                stop = "contact_event"
                break
        return dict(
            rows=rows,
            states=states,
            margin=min(minimum.values(), default=0.0),
            margins=minimum,
            event=event,
            stop=stop,
            max_source_index=maximum_index,
            chunk_id=c["chunk_id"],
            end_tick=c["tick"],
            chunk_deadline=c["deadline"],
        )
