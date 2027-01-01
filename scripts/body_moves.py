"""body_moves: Spot's reaction moves as plain body motion, no Choreographer service or license."""
import logging
import time
from math import cos, pi, sin

LOG = logging.getLogger("moves")

STEP_SEC = 0.05
END_HOLD_SEC = 0.3

LIMITS = {"yaw": 0.40, "pitch_up": 0.45, "pitch_down": 0.35, "roll": 0.25, "z": 0.18}


def smooth(x):
    """0 -> 1 with zero slope at both ends (smoothstep); clamped outside [0, 1]."""
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


def window(t, start, end, ramp):
    """1 inside [start, end], easing in/out over `ramp` s at each edge, 0 outside."""
    return smooth((t - start) / ramp) * smooth((end - t) / ramp)


def keyframes(t, frames):
    """Pose at t, eased between frames [(t, yaw, pitch, roll, z), ...] (held after the last)."""
    if t <= frames[0][0]:
        return frames[0][1:]
    for a, b in zip(frames, frames[1:]):
        if t <= b[0]:
            f = smooth((t - a[0]) / (b[0] - a[0]))
            return tuple(x + (y - x) * f for x, y in zip(a[1:], b[1:]))
    return frames[-1][1:]


def wave_back(t):
    """Play bow (front down, 0.4-1.6 s), then up and a nose-up wiggle side to side (1.9-3.9 s)."""
    yaw, pitch, roll, z = keyframes(t, [
        (0.0, 0.0, 0.0, 0.0, 0.0),
        (0.8, 0.0, 0.30, 0.0, -0.10),
        (1.6, 0.0, 0.30, 0.0, -0.10),
        (2.2, 0.0, -0.15, 0.0, 0.04),
        (3.8, 0.0, -0.15, 0.0, 0.04),
        (4.6, 0.0, 0.0, 0.0, 0.0),
    ])
    w = window(t, 2.0, 3.8, 0.3)
    roll += 0.18 * w * sin(2 * pi * 1.25 * (t - 2.0))
    yaw += 0.10 * w * sin(2 * pi * 1.25 * (t - 2.0))
    return yaw, pitch, roll, z


def fetch_done(t):
    """Tail wag: rear swings side to side 1.4 times a second for ~3 s, a small happy bounce."""
    w = window(t, 0.0, 3.8, 0.6)
    phase = 2 * pi * 1.4 * t
    yaw = 0.20 * w * sin(phase)
    roll = 0.05 * w * sin(phase + pi / 2)
    pitch = -0.06 * w
    z = 0.02 * w * (1 - cos(2 * phase)) / 2
    return yaw, pitch, roll, z


def head_shake(t):
    """fiducial_social/gestures.py "no": yaw +0.2, -0.2, +0.2, -0.2 (0.2 s each), back to level."""
    yaw, pitch, roll, z = keyframes(t, [(0.0, 0.0, 0, 0, 0), (0.2, 0.2, 0, 0, 0), (0.4, -0.2, 0, 0, 0),
                                        (0.6, 0.2, 0, 0, 0), (0.8, -0.2, 0, 0, 0), (1.0, 0.0, 0, 0, 0)])
    return yaw, pitch, roll, z


def sulk(t):
    """Head down, body low, turned a little away (by 1.2 s), held, back up by 4.4 s."""
    return keyframes(t, [(0.0, 0.0, 0.0, 0.0, 0.0), (1.2, 0.25, 0.25, 0.0, -0.08),
                         (3.4, 0.25, 0.25, 0.0, -0.08), (4.4, 0.0, 0.0, 0.0, 0.0)])


def perk(t):
    """Nose up and tall by 0.4 s, two quick bounces, settles by 2.0 s."""
    yaw, pitch, roll, z = keyframes(t, [(0.0, 0.0, 0.0, 0.0, 0.0), (0.4, 0.0, -0.20, 0.0, 0.05),
                                        (1.4, 0.0, -0.20, 0.0, 0.05), (2.0, 0.0, 0.0, 0.0, 0.0)])
    z -= 0.04 * window(t, 0.4, 1.4, 0.15) * (1 - cos(2 * pi * 2.0 * (t - 0.4))) / 2
    return yaw, pitch, roll, z


def play_bow(t):
    """Front down / rear up (nose-down pitch, body a little low) by 0.8 s, the rear wiggling side to"""
    yaw, pitch, roll, z = keyframes(t, [(0.0, 0.0, 0.0, 0.0, 0.0), (0.8, 0.0, 0.35, 0.0, -0.06),
                                        (2.8, 0.0, 0.35, 0.0, -0.06), (3.6, 0.0, 0.0, 0.0, 0.0)])
    yaw += 0.15 * window(t, 0.8, 2.8, 0.3) * sin(2 * pi * 1.2 * (t - 0.8))
    return yaw, pitch, roll, z


def bow_back(t):
    """Down by 1.0 s (nose down, body low), held still to 2.0 s, back up by 3.2 s."""
    return keyframes(t, [(0.0, 0.0, 0.0, 0.0, 0.0), (1.0, 0.0, 0.33, 0.0, -0.12),
                         (2.0, 0.0, 0.33, 0.0, -0.12), (3.2, 0.0, 0.0, 0.0, 0.0)])


ROUTINES = {"wave_back": (wave_back, 4.6), "fetch_done": (fetch_done, 3.8),
            "head_shake": (head_shake, 1.3), "sulk": (sulk, 4.4), "perk": (perk, 2.0), "play_bow": (play_bow, 3.6),
            "bow_back": (bow_back, 3.2)}
FAST_MOVES = {"head_shake"}


def clamp_pose(yaw, pitch, roll, z):
    L = LIMITS
    return (max(-L["yaw"], min(L["yaw"], yaw)), max(-L["pitch_up"], min(L["pitch_down"], pitch)),
            max(-L["roll"], min(L["roll"], roll)), max(-L["z"], min(L["z"], z)))


def samples(name):
    """[(t, yaw, pitch, roll, z)] every STEP_SEC through the move, clamped, ending exactly level."""
    fn, length = ROUTINES[name]
    n = int(round(length / STEP_SEC))
    out = [(k * STEP_SEC, *clamp_pose(*fn(k * STEP_SEC))) for k in range(n)]
    return out + [(length, 0.0, 0.0, 0.0, 0.0)]


def stand_command(t0, points):
    """A stand command whose body follows `points` [(t, yaw, pitch, roll, z)] from local time t0"""
    from bosdyn import geometry
    from bosdyn.api import geometry_pb2, trajectory_pb2
    from bosdyn.api.spot import robot_command_pb2 as spot_command_pb2
    from bosdyn.client.robot_command import RobotCommandBuilder
    from bosdyn.util import seconds_to_duration, seconds_to_timestamp
    traj = trajectory_pb2.SE3Trajectory(reference_time=seconds_to_timestamp(t0))
    for t, yaw, pitch, roll, z in points:
        rot = geometry.EulerZXY(roll=roll, pitch=pitch, yaw=yaw).to_quaternion()
        traj.points.add(pose=geometry_pb2.SE3Pose(position=geometry_pb2.Vec3(z=z), rotation=rot),
                        time_since_reference=seconds_to_duration(t))
    params = spot_command_pb2.MobilityParams(
        body_control=spot_command_pb2.BodyControlParams(base_offset_rt_footprint=traj),
        locomotion_hint=spot_command_pb2.HINT_AUTO)
    return RobotCommandBuilder.synchro_stand_command(params=params)


class BodyMoves:
    """Plays ROUTINES with stand commands. Same interface as fiducial_social.choreo.Choreo."""

    license_ok = True

    def __init__(self, cmd, dry_run=False):
        self.cmd, self.dry_run = cmd, dry_run
        self.name, self.done, self.failed, self.fallen = None, True, False, False
        self._length, self._end = 0.0, None

    def missing_moves(self, name):
        return [] if name in ROUTINES else [name]

    def start(self, name, now=None):
        now = time.time() if now is None else now
        self.name, self.done, self.failed, self.fallen = name, False, False, False
        if name not in ROUTINES:
            LOG.warning("unknown move %r", name)
            self.done, self.failed = True, True
            return
        points = samples(name)
        self._length, self._end = points[-1][0] + END_HOLD_SEC, None
        if self.dry_run:
            LOG.info("[dry-run] move %s (%.1f s)", name, points[-1][0])
            return
        try:
            self.cmd.robot_command(stand_command(now, points))
        except Exception as e:  # noqa: BLE001 - a refused move must not take the main loop down
            LOG.warning("move %s refused: %s", name, e)
            self.done, self.failed = True, True
            return
        LOG.info("move %s (%.1f s)", name, points[-1][0])

    def update(self, now=None):
        now = time.time() if now is None else now
        if self.done:
            return
        if self._end is None:
            self._end = now + self._length
        if now >= self._end:
            self.done = True

    def cancel(self):
        self.done = True
