"""Drives the real SO101 arm through lerobot, plus a pretend arm for working without hardware."""
import logging
import time

logger = logging.getLogger(__name__)

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
FULL_LOAD = 1000  # the motors report load in tenths of a percent of full torque


class Arm:
    """The real arm. Joint angles are in degrees; the gripper is 0-100."""

    def __init__(self, hardware_settings: dict, arm_settings: dict):
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
        connection = hardware_settings["arm"]
        # Only the robot's motor bus and calibration are used, never its connect(): see connect() below.
        self.robot = SO101Follower(SO101FollowerConfig(port=connection["port"], id=connection["id"]))
        self.bus = self.robot.bus
        self.settings = arm_settings
        self.joint_limits = arm_settings["joint_limits_deg"]
        self.read_retries = self.robot.config.num_read_retries
        self.straining_since = None  # when a joint first started pushing too hard, or None

    def connect(self, motors_on: bool = True) -> None:
        """Connect to the arm, leaving it limp, then turn the motors on if `motors_on`.

        Raises ConnectionError if it isn't plugged in, RuntimeError if the motors' calibration doesn't match
        lerobot's calibration file, or if the arm jumps when the motors turn on.
        """
        self.bus.connect()
        if not self.bus.is_calibrated:
            self.bus.disconnect(disable_torque=True)
            raise RuntimeError(f"the motors don't match lerobot's calibration '{self.robot.id}': run lerobot-calibrate")
        self.bus.disable_torque()
        # A motor with torque on drives to its goal, which may be left over from an earlier session.
        # So every goal is set to where the motor already is before anything can turn the torque on.
        self.hold_where_it_is()
        # lerobot's own motor settings (PID, position mode, gripper protection). It turns the torque back on
        # at the end, which is harmless now that every goal is where the motor already is.
        self.robot.configure()
        self.bus.disable_torque()
        # lerobot sets the sharpest acceleration; a gentler one softens every start and stop.
        self.bus.sync_write("Acceleration", {joint: self.settings["motor_acceleration"] for joint in JOINTS})
        if motors_on:
            self.turn_on_motors()

    def turn_on_motors(self) -> None:
        """Make the motors hold the arm where it is now. Raises RuntimeError (motors off again) if the arm jumps."""
        self.hold_where_it_is()
        before = self.read_joint_angles()
        self.bus.enable_torque()
        time.sleep(self.settings["power_up_check_s"])
        after = self.read_joint_angles()
        jump = max(abs(after[joint] - before[joint]) for joint in JOINTS)
        if jump > self.settings["max_jump_on_power_up_deg"]:
            self.turn_off_motors()
            raise RuntimeError(f"the arm jumped {jump:.1f} deg when the motors turned on, so they were turned off")
        self.straining_since = None

    def hold_where_it_is(self) -> None:
        """Set every motor's goal to its present position (raw motor units, so nothing is rounded)."""
        present = self.bus.sync_read("Present_Position", normalize=False, num_retry=self.read_retries)
        self.bus.sync_write("Goal_Position", present, normalize=False)

    def read_joint_angles(self) -> dict[str, float]:
        """Return where all six joints are right now."""
        angles = self.bus.sync_read("Present_Position", num_retry=self.read_retries)
        return {joint: float(angle) for joint, angle in angles.items()}

    def read_motor_loads(self) -> dict[str, float]:
        """Return how hard each motor is working right now, in percent of its full torque (no sign)."""
        loads = self.bus.sync_read("Present_Load", num_retry=self.read_retries)
        return {joint: abs(load) * 100.0 / FULL_LOAD for joint, load in loads.items()}

    def set_joint_targets(self, targets: dict[str, float]) -> dict[str, float]:
        """Tell some or all joints where to go. Values past a joint's safe limit are cut back to the limit.

        A joint never gets a target more than max_step_per_command_deg from where it is, and a joint pushing
        harder than load_give_way_pct is told to stay put. Raises RuntimeError if that lasts blocked_time_s.
        Returns what was actually sent. Doesn't wait for the arm to arrive.
        """
        sent = clamp_to_limits(targets, self.joint_limits)
        present = self.read_joint_angles()
        loads = self.read_motor_loads()
        biggest_step = self.settings["max_step_per_command_deg"]
        straining = []
        for joint in sent:
            if joint == "gripper":
                continue  # the gripper is meant to stall on a piece; its torque limit protects it
            lowest, highest = present[joint] - biggest_step, present[joint] + biggest_step
            sent[joint] = min(max(sent[joint], lowest), highest)
            if loads[joint] > self.settings["load_give_way_pct"]:
                sent[joint] = present[joint]  # stop pushing against whatever is in the way
                straining.append(f"{joint} {loads[joint]:.0f}%")

        if not straining:
            self.straining_since = None
        elif self.straining_since is None:
            self.straining_since = time.monotonic()
            logger.warning("high resistance, not pushing: %s", ", ".join(straining))
        elif time.monotonic() - self.straining_since > self.settings["blocked_time_s"]:
            self.hold_where_it_is()
            raise RuntimeError(f"the arm is blocked ({', '.join(straining)} of full torque for more than "
                               f"{self.settings['blocked_time_s']} s); it is holding still")
        self.bus.sync_write("Goal_Position", sent)
        return sent

    def set_gripper_strength(self, torque_limit: int) -> None:
        """Set how hard the gripper may squeeze (0-1000), so it stops on the piece instead of crushing it."""
        # The working limit, not the stored Max_Torque_Limit: this is called every move, and writing the
        # stored one that often would wear out the motor's memory.
        self.bus.write("Torque_Limit", "gripper", int(torque_limit))

    def turn_off_motors(self) -> None:
        """Let the arm go limp. Never raises."""
        try:
            self.bus.disable_torque(num_retry=self.read_retries)
        except Exception as error:  # this runs on every way out, so it must not hide the original error
            logger.error("could not turn the motors off: %s", error)

    def disconnect(self) -> None:
        """Turn the motors off and close the connection. Safe to call more than once."""
        if self.bus.is_connected:
            self.turn_off_motors()
            self.bus.disconnect(disable_torque=False)


class MockArm:
    """A pretend arm with the same methods as Arm. It simply remembers the last targets it was given."""

    def __init__(self, hardware_settings: dict, arm_settings: dict, starting_joint_angles: dict[str, float]):
        self.joint_limits = arm_settings["joint_limits_deg"]
        self.joint_angles = dict(starting_joint_angles)
        self.gripper_strength = None
        self.motors_on = True

    def connect(self, motors_on: bool = True) -> None:
        """Only remembers whether the motors are on."""
        self.motors_on = motors_on

    def turn_on_motors(self) -> None:
        """Remember that the motors are on."""
        self.motors_on = True

    def read_joint_angles(self) -> dict[str, float]:
        """Return the last targets it was given."""
        return dict(self.joint_angles)

    def read_motor_loads(self) -> dict[str, float]:
        """A pretend arm never strains: 0 for every joint."""
        return {joint: 0.0 for joint in JOINTS}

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
