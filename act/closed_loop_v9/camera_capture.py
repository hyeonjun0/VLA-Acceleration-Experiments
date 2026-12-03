"""Named synchronous camera capture; reject erroneous or unstable GL frames."""

import hashlib
import numpy as np
import mujoco
from robosuite import macros
from robosuite.utils.mjcf_utils import IMAGE_CONVENTION_MAPPING


def gl_errors():
    errors = []
    for _ in range(16):
        code = int(mujoco.mjr_getError())
        if not code:
            return errors
        errors.append(code)
    raise RuntimeError("OpenGL error queue did not drain")


def frame_agreement(a, b):
    delta = np.abs(a.astype(np.int16) - b.astype(np.int16))
    return bool(
        delta.max() == 0 or (delta.max() <= 1 and np.count_nonzero(delta) / delta.size <= 0.001)
    )


def capture_named_cameras(plant):
    mapped, names, width, height = plant.w.key_converter.get_camera_config()
    raw = plant.n._get_observations(force_update=True)
    ctx = plant.n.sim._render_context_offscreen
    audit = []
    for name in names:
        camera_id = plant.n.sim.model.camera_name2id(name)
        if plant.m.camera(camera_id).name != name:
            raise RuntimeError("Camera name/id mismatch")
        previous = None
        stable = None
        errors = []
        mismatches = 0
        agreement = None
        for attempt in range(8):
            ctx.gl_ctx.make_current()
            stale = gl_errors()
            if stale:
                errors.append(dict(attempt=attempt, stage="before_capture", codes=stale))
            mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, ctx.con)
            mujoco.mjr_restoreBuffer(ctx.con)
            ctx.render(width, height, camera_id=camera_id)
            mujoco.mjr_finish()
            bad = gl_errors()
            if bad:
                errors.append(dict(attempt=attempt, stage="render", codes=bad))
                previous = None
                continue
            frame = np.array(ctx.read_pixels(width, height), copy=True)
            bad = gl_errors()
            if bad:
                errors.append(dict(attempt=attempt, stage="read", codes=bad))
                previous = None
                continue
            if int(ctx.cam.fixedcamid) != camera_id:
                raise RuntimeError("Renderer changed camera id")
            if previous is not None:
                if frame_agreement(frame, previous):
                    delta = np.abs(frame.astype(np.int16) - previous.astype(np.int16))
                    agreement = dict(
                        max_difference=int(delta.max()),
                        changed_channels=int(np.count_nonzero(delta)),
                        fraction=float(np.count_nonzero(delta) / delta.size),
                    )
                    stable = frame
                    break
                mismatches += 1
            previous = frame
        if stable is None:
            plant.camera_failure = dict(
                tick=plant.live["tick"], camera=name, errors=errors, mismatches=mismatches
            )
            raise RuntimeError(
                "No two clean identical stationary frames: " + repr(plant.camera_failure)
            )
        raw[name + "_image"] = stable[:: IMAGE_CONVENTION_MAPPING[macros.IMAGE_CONVENTION]].copy()
        audit.append(
            dict(
                camera=name,
                camera_id=camera_id,
                render_count=attempt + 1,
                gl_errors=errors,
                frame_mismatch_retries=mismatches,
                frame_agreement=agreement,
                sha256=hashlib.sha256(stable.tobytes()).hexdigest(),
            )
        )
    return plant.w.get_observation(raw), audit
