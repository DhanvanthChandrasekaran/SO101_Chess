"""Drives the real SO101 arm through lerobot, plus a pretend arm for working without hardware."""


class Arm:
    """The real arm. Joint angles are in degrees; the gripper is 0-100."""

    def __init__(self, hardware_settings: dict, arm_settings: dict):
        raise NotImplementedError

    def connect(self) -> None:
        """Connect to the arm. Raises ConnectionError if it isn't plugged in."""
        raise NotImplementedError

    def read_joint_angles(self) -> dict[str, float]:
        """Return where all six joints are right now."""
        raise NotImplementedError

    def set_joint_targets(self, targets: dict[str, float]) -> dict[str, float]:
        """Tell some or all joints where to go. Values past a joint's safe limit are cut back to the limit.

        Returns what was actually sent. Doesn't wait for the arm to arrive.
        """
        raise NotImplementedError

    def set_gripper_strength(self, torque_limit: int) -> None:
        """Set how hard the gripper may squeeze (0-1000), so it stops on the piece instead of crushing it."""
        raise NotImplementedError

    def turn_off_motors(self) -> None:
        """Let the arm go limp. Never raises."""
        raise NotImplementedError

    def disconnect(self) -> None:
        """Close the connection. Safe to call more than once."""
        raise NotImplementedError


class MockArm:
    """A pretend arm with the same methods as Arm. It simply remembers the last targets it was given."""

    def __init__(self, hardware_settings: dict, arm_settings: dict, starting_joint_angles: dict[str, float]):
        self.joint_limits = arm_settings["joint_limits_deg"]
        self.joint_angles = dict(starting_joint_angles)
        self.gripper_strength = None
        self.motors_on = True

    def connect(self) -> None:
        """Does nothing."""

    def read_joint_angles(self) -> dict[str, float]:
        """Return the last targets it was given."""
        return dict(self.joint_angles)

    def set_joint_targets(self, targets: dict[str, float]) -> dict[str, float]:
        """Cut values back to the safe limits, remember them, and return them."""
        sent = clamp_to_limits(targets, self.joint_limits)
        self.joint_angles.update(sent)
        return sent

    def set_gripper_strength(self, torque_limit: int) -> None:
        """Remember the value."""
        self.gripper_strength = torque_limit

    def turn_off_motors(self) -> None:
        """Remember that the motors were turned off."""
        self.motors_on = False

    def disconnect(self) -> None:
        """Does nothing."""


def clamp_to_limits(targets: dict[str, float], joint_limits: dict) -> dict[str, float]:
    """Cut each target back into its joint's limits (degrees; a null limit means none). The gripper stays within 0-100."""
    clamped = {}
    for joint, value in targets.items():
        lowest, highest = (0.0, 100.0) if joint == "gripper" else joint_limits.get(joint, (None, None))
        if lowest is not None:
            value = max(value, lowest)
        if highest is not None:
            value = min(value, highest)
        clamped[joint] = float(value)
    return clamped
