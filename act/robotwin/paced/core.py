"""Causal, offline multi-clock execution. No robot or ML dependencies.

All clocks are quantized upward to physics ticks: events never happen early.
Inference may block wall time, but its answer is hidden until simulated latency
has elapsed; the intervening physics steps use the previous command.
"""

from dataclasses import dataclass, field, asdict
from fractions import Fraction
import heapq
import math


def ceil_fraction(value):
    return -(-value.numerator // value.denominator)


class Clock:
    """Independent rational-period clock with phase and no accumulated drift."""

    def __init__(self, hz, physics_hz, phase_s=0):
        self.hz = Fraction(str(hz))
        self.physics = Fraction(str(physics_hz))
        self.phase = Fraction(str(phase_s))
        if not 0 < self.hz <= self.physics or self.phase < 0:
            raise ValueError("Require 0 < event Hz <= physics Hz, phase >= 0")
        self.index = 0
        self.next_tick = ceil_fraction(self.phase * self.physics)

    def event(self, tick):
        if tick < self.next_tick:
            return None
        if tick != self.next_tick:
            raise ValueError("Missed physics tick")
        ideal = self.phase + self.index / self.hz
        self.index += 1
        self.next_tick = ceil_fraction((self.phase + self.index / self.hz) * self.physics)
        return {
            "ideal_s": float(ideal),
            "quantization_s": float(Fraction(tick, 1) / self.physics - ideal),
        }


@dataclass
class Config:
    physics_hz: int = 250
    rates: dict = field(
        default_factory=lambda: {
            "camera": 30,
            "state": 100,
            "observation": 30,
            "inference": 2,
            "adoption": 250,
            "command": 30,
            "actuator": 250,
            "success": 250,
        }
    )
    phases_s: dict = field(default_factory=dict)
    camera_latency_s: float = 0
    state_latency_s: float = 0
    command_latency_s: float = 0
    inference_latency_mode: str = "measured"
    inference_latency_s: float = 0.04
    source_hz: float = 30
    speed: float = 1
    resampling: str = "auto"
    interpolation: str = "linear"
    action_representation: str = "absolute_q"
    delta_joint_indices: list = field(default_factory=lambda: list(range(6)) + list(range(7, 13)))
    policy_state_source: str = "native_target"
    max_camera_age_s: float = 0.5
    max_state_age_s: float = 0.5
    episode_s: float = 12
    stop_on_success: bool = True
    inference_trigger: str = "periodic"
    execution_commands: int = 8
    wall_idle_s: float = 0

    def validate(self):
        expected = {
            "camera",
            "state",
            "observation",
            "inference",
            "adoption",
            "command",
            "actuator",
            "success",
        }
        if set(self.rates) != expected or not set(self.phases_s) <= expected:
            raise ValueError("Unexpected/missing clocks")
        if type(self.physics_hz) is not int or self.physics_hz <= 0:
            raise ValueError("physics_hz must be a positive integer")
        for key, hz in self.rates.items():
            Clock(hz, self.physics_hz, self.phases_s.get(key, 0))
        for key in (
            "camera_latency_s",
            "state_latency_s",
            "command_latency_s",
            "inference_latency_s",
            "wall_idle_s",
        ):
            if not math.isfinite(getattr(self, key)) or getattr(self, key) < 0:
                raise ValueError("Invalid latency")
        for key in ("source_hz", "speed", "episode_s", "max_camera_age_s", "max_state_age_s"):
            if not math.isfinite(getattr(self, key)) or getattr(self, key) <= 0:
                raise ValueError("Invalid positive value")
        if self.inference_latency_mode not in ("fixed", "measured"):
            raise ValueError("Unknown inference latency mode")
        if self.inference_trigger not in ("periodic", "command_budget"):
            raise ValueError("Unknown inference trigger")
        if type(self.execution_commands) is not int or self.execution_commands < 1:
            raise ValueError("execution_commands must be a positive integer")
        if self.inference_trigger == "command_budget":
            # The count is of distinct references actually latched, not servo ticks.
            # Keep this first implementation auditable: no dropped command packets.
            for name in ("actuator", "adoption", "inference"):
                if self.rates[name] != self.physics_hz or self.phases_s.get(name, 0) != 0:
                    raise ValueError("Budget mode requires physics-rate, zero-phase " + name)
            if self.command_latency_s != 0:
                raise ValueError("Budget mode currently requires zero command transport delay")
        if self.action_representation not in ("absolute_q", "delta_q_anchor"):
            raise ValueError("No implicit delta semantics")
        if self.policy_state_source not in ("native_target", "encoder"):
            raise ValueError("Unknown policy state source")
        if self.resampling not in ("auto", "linear_all") or self.interpolation not in (
            "linear",
            "zoh",
        ):
            raise ValueError("Unsupported resampling")
        if len(set(self.delta_joint_indices)) != len(self.delta_joint_indices) or any(
            type(i) is not int or not 0 <= i < 14 for i in self.delta_joint_indices
        ):
            raise ValueError("Invalid delta coordinate mask")
        return self


class Trajectory:
    """Decode delta to q BEFORE resampling; encode back against the SAME anchor.

    Delta action coordinates must be declared explicitly. Grippers stay absolute by
    default. Auto mode uses floor-index subsampling for M<1, interpolation for M>=1.
    """

    def __init__(self, actions, anchor, origin_tick, config):
        self.cfg = config
        self.anchor = list(anchor)
        self.origin_tick = origin_tick
        if len(anchor) != 14 or not actions or any(len(a) != 14 for a in actions):
            raise ValueError("Expected nonempty H x 14 chunk and 14-D anchor")
        if not all(math.isfinite(float(v)) for row in [anchor, *actions] for v in row):
            raise ValueError("Non-finite action/state")
        self.q = [[float(v) for v in row] for row in actions]
        if config.action_representation == "delta_q_anchor":
            for row in self.q:
                for j in config.delta_joint_indices:
                    row[j] += anchor[j]
        self.m = config.rates["command"] / (config.speed * config.source_hz)

    def sample(self, tick):
        u = (tick - self.origin_tick) / self.cfg.physics_hz * self.cfg.speed * self.cfg.source_hz
        if u < 0 or u > len(self.q) - 1 + 1e-9:
            return None
        u = min(u, len(self.q) - 1)
        i = int(math.floor(u))
        use_floor = self.cfg.interpolation == "zoh" or (
            self.cfg.resampling == "auto" and self.m < 1
        )
        w = 0 if use_floor else u - i
        j = min(i + 1, len(self.q) - 1)
        q = [(1 - w) * a + w * b for a, b in zip(self.q[i], self.q[j])]
        encoded = q[:]
        if self.cfg.action_representation == "delta_q_anchor":
            for k in self.cfg.delta_joint_indices:
                encoded[k] -= self.anchor[k]
        decoded = encoded[:]
        if self.cfg.action_representation == "delta_q_anchor":
            for k in self.cfg.delta_joint_indices:
                decoded[k] += self.anchor[k]
        error = max(abs(a - b) for a, b in zip(decoded, q))
        return {
            "q": decoded,
            "encoded": encoded,
            "source_index": u,
            "left_index": i,
            "weight": w,
            "roundtrip_error": error,
            "method": "subsample"
            if self.cfg.resampling == "auto" and self.m < 1
            else self.cfg.interpolation,
        }


class Engine:
    """One episode; adapter supplies capture, predict, drive, physics and checks.

    At a tick: acquire/release sensors -> publish observation -> complete inference
    -> request inference -> adopt ready chunk -> generate/deliver command -> drive
    -> physics step -> success. Zero latency may propagate within the same tick.
    """

    def __init__(self, config, adapter, sink=lambda event: None):
        self.cfg = config.validate()
        self.adapter = adapter
        self.sink = sink
        self.clocks = {
            k: Clock(v, config.physics_hz, config.phases_s.get(k, 0))
            for k, v in config.rates.items()
        }
        self.queue = []
        self.serial = 0
        self.latest = {}
        self.observation = None
        self.pending = None
        self.ready = None
        self.active = None
        self.target = list(adapter.initial_target())
        self.request_id = 0
        self.counts = {}
        self.success = False
        self.first_success_tick = None
        self.command_id = 0
        self.target_packet = None
        self.last_applied_command_id = None
        self.segments = []

    def close_segment(self, tick, reason):
        item = self.active
        if item is None:
            return
        row = {
            "request_id": item["id"],
            "reason": reason,
            "requested_commands": self.cfg.execution_commands,
            "generated_commands": item["command_count"],
            "applied_commands": item["applied_count"],
            "first_command_tick": item.get("first_command_tick"),
            "last_command_tick": item.get("last_command_tick"),
            "close_tick": tick,
        }
        self.segments.append(row)
        self.emit("execution_segment_closed", tick, **row)
        self.active = None

    def emit(self, event, tick, **values):
        self.counts[event] = self.counts.get(event, 0) + 1
        self.sink({"event": event, "tick": tick, "time_s": tick / self.cfg.physics_hz, **values})

    def delay_ticks(self, seconds):
        return ceil_fraction(Fraction(str(seconds)) * self.cfg.physics_hz)

    def schedule(self, kind, tick, delay, payload):
        self.serial += 1
        heapq.heappush(self.queue, (tick + self.delay_ticks(delay), self.serial, kind, payload))

    def deliver(self, tick):
        while self.queue and self.queue[0][0] <= tick:
            release, _, kind, item = heapq.heappop(self.queue)
            if kind in ("camera", "state"):
                self.latest[kind] = item
                self.emit(
                    kind + "_delivered",
                    tick,
                    capture_tick=item["capture_tick"],
                    release_tick=release,
                )
            elif kind == "inference":
                self.ready = item
                self.pending = None
                self.emit(
                    "inference_ready",
                    tick,
                    request_id=item["id"],
                    origin_tick=item["trajectory"].origin_tick,
                )
            elif kind == "command":
                self.target = item["q"]
                self.target_packet = item
                self.emit(
                    "command_delivered",
                    tick,
                    generated_tick=item["generated_tick"],
                    request_id=item["id"],
                    command_id=item["command_id"],
                )

    def run(self):
        n_ticks = ceil_fraction(Fraction(str(self.cfg.episode_s)) * self.cfg.physics_hz)
        for tick in range(n_ticks):
            due = {}
            for name, clock in self.clocks.items():
                event = clock.event(tick)
                if event is not None:
                    due[name] = True
                    self.emit("clock_" + name, tick, **event)
            for kind in ("camera", "state"):
                if kind in due:
                    data = (
                        self.adapter.capture_camera()
                        if kind == "camera"
                        else self.adapter.capture_state(self.cfg.policy_state_source)
                    )
                    self.schedule(
                        kind,
                        tick,
                        getattr(self.cfg, kind + "_latency_s"),
                        {"data": data, "capture_tick": tick},
                    )
                    self.emit(kind + "_captured", tick)
            self.deliver(tick)
            if "observation" in due and "camera" in self.latest and "state" in self.latest:
                self.observation = {k: self.latest[k] for k in ("camera", "state")}
                self.emit(
                    "observation_published",
                    tick,
                    camera_tick=self.observation["camera"]["capture_tick"],
                    state_tick=self.observation["state"]["capture_tick"],
                )
            budget_mode = self.cfg.inference_trigger == "command_budget"
            if budget_mode and "command" in due and self.active is not None:
                if self.active["applied_count"] >= self.cfg.execution_commands:
                    self.close_segment(tick, "budget_exhausted")
                elif self.active["trajectory"].sample(tick) is None:
                    self.close_segment(tick, "chunk_expired")
            request_due = "inference" in due
            if budget_mode:
                # Request on the NEXT command boundary after K command intervals.
                # During inference the last target remains latched; no extra prefix.
                request_due = (
                    request_due and "command" in due and self.active is None and self.ready is None
                )
            if request_due:
                if self.pending is not None:
                    self.emit("inference_skipped_busy", tick)
                elif self.observation is None:
                    self.emit("inference_skipped_no_observation", tick)
                else:
                    obs = self.observation
                    ages = {
                        k: (tick - obs[k]["capture_tick"]) / self.cfg.physics_hz
                        for k in ("camera", "state")
                    }
                    if any(ages[k] > getattr(self.cfg, "max_" + k + "_age_s") for k in ages):
                        self.emit("inference_skipped_stale", tick, ages_s=ages)
                    else:
                        prediction = self.adapter.predict(obs, self.request_id)
                        latency = (
                            self.cfg.inference_latency_s
                            if self.cfg.inference_latency_mode == "fixed"
                            else prediction["wall_s"]
                        )
                        if "recorded_latency_s" in prediction:
                            latency = prediction["recorded_latency_s"]
                            if tick != prediction["recorded_request_tick"]:
                                raise ValueError(
                                    f"Request {self.request_id} starts at a different physics tick"
                                )
                        trajectory = Trajectory(
                            prediction["actions"],
                            obs["state"]["data"],
                            obs["state"]["capture_tick"],
                            self.cfg,
                        )
                        self.pending = {"id": self.request_id, "trajectory": trajectory}
                        self.schedule("inference", tick, latency, self.pending)
                        self.emit(
                            "inference_requested",
                            tick,
                            request_id=self.request_id,
                            latency_s=latency,
                            release_tick=tick + self.delay_ticks(latency),
                            camera_age_s=ages["camera"],
                            state_age_s=ages["state"],
                            origin_tick=trajectory.origin_tick,
                            chunk_length=len(trajectory.q),
                            measured_wall_s=prediction["wall_s"],
                            model_compute_s=prediction.get("compute_s"),
                            chunk_hash=prediction.get("sha256"),
                        )
                        self.request_id += 1
            self.deliver(tick)
            if "adoption" in due and self.ready is not None:
                if self.ready["trajectory"].sample(tick) is None:
                    self.emit("chunk_rejected_expired", tick, request_id=self.ready["id"])
                else:
                    self.active = self.ready
                    self.active.update(command_count=0, applied_count=0)
                    self.emit(
                        "chunk_adopted",
                        tick,
                        request_id=self.active["id"],
                        origin_tick=self.active["trajectory"].origin_tick,
                    )
                self.ready = None
            if "command" in due:
                sample = self.active["trajectory"].sample(tick) if self.active else None
                if sample is None:
                    self.emit("command_hold_no_valid_chunk", tick)
                else:
                    self.active["command_count"] += 1
                    self.active.setdefault("first_command_tick", tick)
                    self.active["last_command_tick"] = tick
                    packet_id = self.command_id
                    self.command_id += 1
                    self.schedule(
                        "command",
                        tick,
                        self.cfg.command_latency_s,
                        {
                            "q": sample["q"],
                            "generated_tick": tick,
                            "id": self.active["id"],
                            "command_id": packet_id,
                        },
                    )
                    self.emit(
                        "command_generated",
                        tick,
                        request_id=self.active["id"],
                        command_id=packet_id,
                        execution_command_index=self.active["command_count"],
                        **sample,
                    )
            self.deliver(tick)
            if "actuator" in due:
                self.adapter.apply(self.target)
                self.emit("actuator_applied", tick, q=self.target)
                if (
                    self.target_packet is not None
                    and self.target_packet["command_id"] != self.last_applied_command_id
                ):
                    packet = self.target_packet
                    self.last_applied_command_id = packet["command_id"]
                    if self.active is not None and self.active["id"] == packet["id"]:
                        self.active["applied_count"] += 1
                    self.emit(
                        "command_first_applied",
                        tick,
                        request_id=packet["id"],
                        command_id=packet["command_id"],
                        generated_tick=packet["generated_tick"],
                    )
            self.adapter.step()
            self.emit("physics", tick + 1, encoder=self.adapter.encoder(), target=self.target)
            if "success" in due:
                success = bool(self.adapter.check_success())
                self.emit("success_checked", tick + 1, success=success)
                if success and self.first_success_tick is None:
                    self.first_success_tick = tick + 1
                self.success |= success
                if success and self.cfg.stop_on_success:
                    break
        if self.cfg.inference_trigger == "command_budget":
            self.close_segment(
                tick + 1, "success" if self.success and self.cfg.stop_on_success else "episode_end"
            )
        return {
            "status": "completed",
            "physics_ticks": tick + 1,
            "simulated_seconds": (tick + 1) / self.cfg.physics_hz,
            "success": self.success,
            "first_success_tick": self.first_success_tick,
            "event_counts": self.counts,
            "config": asdict(self.cfg),
            "pending_deliveries_at_end": len(self.queue),
            "execution_segments": self.segments,
            "nominal_execution_horizon_s": self.cfg.execution_commands / self.cfg.rates["command"]
            if self.cfg.inference_trigger == "command_budget"
            else None,
            "inference_trigger": self.cfg.inference_trigger,
        }
