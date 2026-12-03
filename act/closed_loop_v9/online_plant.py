"""Legacy causal decoder with an explicit, snapshot-able source clock."""

from pathlib import Path
import sys, copy, math
import numpy as np

ROOT = Path(__file__).resolve().parent
LEGACY = ROOT / "reference"
sys.path.insert(0, str(LEGACY))
from common import matched_environment, restore_initial, goals, plain
from online import CausalDecoder
from replay import DirectGoals, bits
from timing import action_vector, sample_goals
from online_sensor import OnlineSensor, check_constraints
from sensor_reference import simple


class Plant:
    def __init__(self, source, task, seed, hz, cal):
        self.env = matched_environment(task, seed, source)
        self.w = self.env.unwrapped
        self.n = self.w.env
        self.initial = restore_initial(self.n, source)
        self.scene = self.w._scene_match
        self.hook = DirectGoals(self.n)
        self.decoder = CausalDecoder(self.n, self.w, self.hook)
        self.sensor = OnlineSensor(self.n, task, cal)
        self.cal = cal
        self.hz = hz
        self.dt = 0.002
        self.start = float(self.d.time)
        self.state = dict(
            tick=0,
            command=0,
            phase_offset=0.0,
            phase_anchor_s=0.0,
            rate=None,
            si=-1,
            chunk=None,
            current=None,
            forecast=None,
            held=None,
            vec=None,
            last_bits=None,
            new_chunk=False,
            success=False,
            obs_tick=0,
        )
        self.obs = self.w.get_observation(self.n._get_observations(force_update=True))
        self.rows = []
        self.commands = []
        self.events = []
        self.inferences = []
        self.check_states = []
        self.times = []
        self.qpos = []
        self.qvel = []
        self.tracked = [
            self.n,
            self.n.robots[0],
            self.n.robots[0].composite_controller,
            *self.n.robots[0].part_controllers.values(),
            *self.n.robots[0].gripper.values(),
            *self.n._observables.values(),
            *self.n.fixtures.values(),
        ]

    def clear_logs(self):
        self.rows = []
        self.commands = []
        self.events = []
        self.inferences = []
        self.check_states = []
        self.times = []
        self.qpos = []
        self.qvel = []

    @property
    def d(self):
        return self.n.sim.data._data

    @property
    def m(self):
        return self.n.sim.model._model

    def put_chunk(self, chunk):
        st = self.state
        st.update(
            chunk=chunk,
            phase_offset=0.0,
            phase_anchor_s=st["command"] / self.hz,
            si=-1,
            new_chunk=True,
        )

    def progress(self):
        s = self.state
        return (
            s["phase_offset"] + (s["tick"] * 0.002 - s["phase_anchor_s"]) * (s["rate"] or 0.0) * 20
        )

    def set_rate(self, speed):
        s = self.state
        if s["rate"] is not None and s["rate"] != speed:
            phase = self.progress()
            s["phase_offset"] = phase
            s["phase_anchor_s"] = s["tick"] * 0.002
        s["rate"] = speed

    def next_tick(self, command):
        return math.ceil(command * 500 / self.hz - 1e-10)

    def snapshot(self):
        return dict(
            data=copy.copy(self.d),
            tracked=[
                {k: copy.deepcopy(v) for k, v in vars(o).items() if simple(v) or k == "_regions"}
                for o in self.tracked
            ],
            state=copy.deepcopy(self.state),
            sensor=self.sensor.capture(),
            obs=copy.deepcopy(self.obs),
            cache=copy.deepcopy(self.n._obs_cache),
            hook_current=copy.deepcopy(self.hook.current),
            hook_mode=self.hook.mode,
            visual={k: getattr(self.m, k).copy() for k in ["site_rgba", "site_size", "geom_rgba"]},
        )

    def restore(self, s):
        self.n.sim.data._data = copy.copy(s["data"])
        for o, attrs in zip(self.tracked, s["tracked"]):
            for k, v in attrs.items():
                setattr(o, k, copy.deepcopy(v))
        self.state = copy.deepcopy(s["state"])
        self.sensor.reset_capture(s["sensor"])
        self.obs = copy.deepcopy(s["obs"])
        self.n._obs_cache = copy.deepcopy(s["cache"])
        self.hook.current = copy.deepcopy(s["hook_current"])
        self.hook.mode = s["hook_mode"]
        for k, v in s["visual"].items():
            getattr(self.m, k)[:] = v

    def interval(self, speed, record=False, constraints=True):
        self.set_rate(speed)
        st = self.state
        end = self.next_tick(st["command"] + 1)
        bad = {}
        observed = []
        while st["tick"] < end:
            tick = st["tick"]
            due = tick == self.next_tick(st["command"])
            phase = self.progress()
            chunk = st["chunk"]
            index = min(int(math.floor(phase + 1e-9)), len(chunk) - 1)
            self.n.sim.step1()
            source_due = index != st["si"]
            if source_due:
                if index != st["si"] + 1:
                    raise RuntimeError("Source knot skipped")
                st["si"] = index
                if st["current"] is not None and not st["new_chunk"]:
                    for part, fields in st["current"].items():
                        for k, v in fields.items():
                            setattr(self.hook.cc.part_controllers[part], k, np.asarray(v).copy())
                st["current"], st["forecast"] = self.decoder.decode(
                    chunk[index], chunk[min(index + 1, len(chunk) - 1)]
                )
                b = bits(chunk[index])
                self.hook.mode = b[1]
                if b != st["last_bits"] and record:
                    self.events.append(dict(tick=tick, source_index=index, bits=b))
                st["last_bits"] = b
            if due:
                fraction = max(0.0, min(phase - index, 1.0)) if index < len(chunk) - 1 else 0.0
                st["held"], _, _ = sample_goals([st["current"], st["forecast"]], fraction, 1, speed)
                st["vec"] = action_vector(self.w, chunk[index])
                if record:
                    self.commands.append(
                        dict(tick=tick, source_index=index, weight=fraction, effective_rate=speed)
                    )
            for part, fields in st["current"].items():
                if "gripper" in part:
                    st["held"][part] = {k: np.asarray(v).copy() for k, v in fields.items()}
            self.hook.current = st["held"]
            self.hook.set_goal(st["vec"])
            self.n._pre_action(st["vec"].copy(), policy_step=due or source_due)
            before = self.sensor.before()
            self.n.sim.step2()
            row = self.sensor.sample(before, chunk[index], truth=record)
            self.n._update_observables()
            st["tick"] += 1
            st["new_chunk"] = False
            if constraints:
                for reason in check_constraints(row, self.cal):
                    bad[reason] = bad.get(reason, 0) + 1
            observed.append(row)
            if record:
                self.rows.append(row)
                self.qpos.append(self.d.qpos.copy())
                self.qvel.append(self.d.qvel.copy())
            if st["tick"] % 25 == 0:
                self.n.timestep += 1
                self.n.cur_time = float(self.d.time)
                self.n._post_action(st["vec"])
                st["success"] = bool(self.n._check_success())
                if record:
                    self.obs = self.w.get_observation(self.n._get_observations(force_update=False))
                st["obs_tick"] = st["tick"]
                if record:
                    self.check_states.append(np.r_[self.d.qpos.copy(), self.d.qvel.copy()])
                    self.times.append(st["tick"] * 0.002)
                if st["success"]:
                    break
        st["command"] += 1
        return bad, observed

    def close(self):
        self.hook.close()
        self.env.close()
