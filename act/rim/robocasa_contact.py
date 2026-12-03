# =============================================================================
# Module: robust_scheduling.robocasa_contact
# Purpose: Measure contact-only arm torque at every native physics interval
# =============================================================================
import mujoco
import numpy as np


class ContactTrace:
    def __init__(self, native):
        """
        Instrument completed physics intervals without changing simulator state.

        Parameters:
            native: Native RoboSuite environment after reset.
        Returns:
            None.
        """
        self.native = native
        self.model, self.data = native.sim.model._model, native.sim.data._data
        self.arm_indices = np.asarray(native.robots[0].part_controllers["right"].qvel_index)
        self.rows = []
        self.method = "step2" if native.lite_physics else "step"
        self.original = getattr(native.sim, self.method)
        setattr(native.sim, self.method, self.step)

    def step(self):
        """
        Advance once, then read the contact solution used for that interval.

        Parameters:
            None.
        Returns:
            Result of the upstream physics step.
        """
        result = self.original()
        total = np.zeros(self.model.nv)
        max_arm_contact_force = 0.0
        # Generalized projection excludes contacts that cannot load the arm.
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            if contact.efc_address < 0:
                continue
            force = np.zeros(6)
            mujoco.mj_contactForce(self.model, self.data, index, force)
            rotation = contact.frame.reshape(3, 3).T
            world_force, world_torque = rotation @ force[:3], rotation @ force[3:]
            projected = np.zeros(self.model.nv)
            for sign, geom in ((-1.0, contact.geom1), (1.0, contact.geom2)):
                body = self.model.geom_bodyid[geom]
                if body > 0:
                    mujoco.mj_applyFT(
                        self.model,
                        self.data,
                        sign * world_force,
                        sign * world_torque,
                        contact.pos,
                        body,
                        projected,
                    )
            total += projected
            if np.linalg.norm(projected[self.arm_indices]) > 1e-8:
                max_arm_contact_force = max(
                    max_arm_contact_force, float(np.linalg.norm(world_force))
                )
        self.rows.append(
            [
                float(self.data.time),
                float(np.linalg.norm(total[self.arm_indices])),
                max_arm_contact_force,
            ]
        )
        return result

    def close(self):
        """
        Restore the simulator method after measurement.

        Parameters:
            None.
        Returns:
            None.
        """
        setattr(self.native.sim, self.method, self.original)
