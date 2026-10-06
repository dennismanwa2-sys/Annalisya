"""Task: reach goals stated in the robot's own senses (Phase 6).

The go-to task needed the ball's true position, which the real ball never
knows. These goals only use numbers the real robot measures itself:

    speed     how fast the drive motor turns (encoder), rad/s
    turn      how fast the ball turns left/right (gyro, around "up"), rad/s
    distance  how far away whatever is straight ahead is (laser), m
    tilt      how far the laser points down (+) or up (-), from the IMU's
              gravity reading, rad

A goal = a target for some of these, plus a mask saying which ones count.
"Roll at 4 rad/s" masks only speed; "stop 30 cm from what's ahead" masks
distance, speed (0) and tilt (0). Why tilt: the laser rides on the swinging
pendulum, so a tilted laser sees the floor. Without the tilt condition the
brain learned to rock in place and aim the laser at the floor instead of
rolling to the wall.

Rewards are computed from observations, never from privileged info, so the
same reward can be checked on the real robot.
"""

import numpy as np

FEATURES = ("speed", "turn", "distance", "tilt")
SCALE = np.array([8.0, 1.5, 1.2, 0.3])        # typical size of each feature
TOLERANCE = np.array([1.0, 0.3, 0.08, 0.07])  # "close enough" counts as on target
# "Stopped" in front of something uses the speed tolerance too. (Loosening this
# to 1.5 rad/s and the distance to 12 cm was tried: it didn't train better.)
STOPPED_TOLERANCE = 1.0
TRUST_LASER_TILT = 0.1  # rad (~6 deg): beyond this the laser may be seeing the floor
LASER_MAX = 1.2
GOAL_SECONDS = 8.0     # each goal lasts this long (approach needs time to reach a wall)
EPISODE_SECONDS = 24.0  # 3 goals per episode

# name: function(rng) -> (target, mask)
GOAL_TYPES = {
    "speed": lambda rng: ([rng.uniform(-8, 8), 0, 0, 0], [1, 0, 0, 0]),
    "turn": lambda rng: ([0, rng.uniform(-1.2, 1.2), 0, 0], [0, 1, 0, 0]),
    "speed+turn": lambda rng: ([rng.uniform(2, 5) * rng.choice([-1, 1]),
                                rng.uniform(-1.0, 1.0), 0, 0], [1, 1, 0, 0]),
    # 15-60 cm: a laser within the tilt tolerance can't reach the floor that close
    "approach": lambda rng: ([0, 0, rng.uniform(0.15, 0.6), 0], [1, 0, 1, 1]),
    "still": lambda rng: ([0, 0, 0, 0], [1, 1, 0, 0]),
}


class SensorGoals:
    """Turns (stacked) observations into goal features, scores them, and builds
    the brain's input. Works on single observations or batches."""

    def __init__(self, obs_names, frames=1):
        self.frame = len(obs_names)
        self.frames = frames
        self.speed = obs_names.index("drive_speed")
        self.gyro = [obs_names.index(f"gyro_{axis}") for axis in "xyz"]
        self.gravity = [obs_names.index(f"gravity_{axis}") for axis in "xyz"]
        # No laser (the real ball's shell blocks it): distance always reads "nothing".
        self.distance = obs_names.index("distance") if "distance" in obs_names else None

    def features(self, obs):
        """[speed, turn, distance, tilt] in real units. Speed and turn are averaged over
        the remembered frames (the gyro wobbles with the pendulum); distance is
        the newest reading."""
        obs = np.asarray(obs)
        stacked = obs.reshape(*obs.shape[:-1], self.frames, self.frame)
        speed = stacked[..., self.speed].mean(-1) * 15.0      # undo the /15 normalization
        gyro = stacked[..., self.gyro] * 5.0                 # rad/s
        up = -stacked[..., self.gravity]                     # gravity points down
        up = up / (np.linalg.norm(up, axis=-1, keepdims=True) + 1e-9)
        turn = (gyro * up).sum(-1).mean(-1)                  # rotation around "up"
        distance = (stacked[..., -1, self.distance] * 1.2    # undo the /1.2 normalization
                    if self.distance is not None else np.full(speed.shape, LASER_MAX))
        tilt = np.arcsin(np.clip(-up[..., -1, 0], -1, 1))    # laser axis is the IMU's x
        return np.stack([speed, turn, distance, tilt], axis=-1)

    @staticmethod
    def reward(features, target, mask):
        """0 when on target, negative the further off it is, +1 bonus when every
        masked feature is within tolerance.

        For distance goals only the distance counts along the way; "stopped" and
        "level" just have to hold at the end (the bonus). Otherwise rolling toward
        a far wall looks like a bad idea: it costs speed and tilt penalties long
        before the laser can see the wall getting closer. And a tilted laser is
        treated as seeing nothing: otherwise tipping it at the floor would look
        like getting closer to a wall.
        """
        mask = np.asarray(mask)
        along_the_way = mask.copy()
        along_the_way[..., [0, 3]] *= 1 - mask[..., 2:3]
        features = np.array(features, dtype=np.float32)
        tilted = np.abs(features[..., 3]) > TRUST_LASER_TILT
        features[..., 2] = np.where(tilted, LASER_MAX, features[..., 2])
        error = np.abs(features - target) / SCALE * along_the_way
        return -error.sum(-1) + SensorGoals.on_target(features, target, mask)

    @staticmethod
    def hindsight_target(achieved, mask):
        """The goal that `achieved` would have satisfied, in the same form as real
        goals, and whether it's usable. Distance goals always mean "stopped and
        level", so those stay 0. They're only usable when a level laser actually
        saw something: "nothing ahead" is satisfied by standing still anywhere,
        and learning that taught the brain to stand still for every approach."""
        target = np.array(achieved, dtype=np.float32)
        is_distance = np.asarray(mask)[..., 2] > 0
        tilted = np.abs(target[..., 3]) > TRUST_LASER_TILT
        target[..., 2] = np.where(tilted, LASER_MAX, target[..., 2])
        target[..., 0] = np.where(is_distance, 0.0, target[..., 0])
        target[..., 3] = np.where(is_distance, 0.0, target[..., 3])
        usable = ~is_distance | (target[..., 2] < LASER_MAX - 0.05)
        return target, usable

    @staticmethod
    def on_target(features, target, mask):
        mask = np.asarray(mask)
        tolerance = np.broadcast_to(TOLERANCE, mask.shape).copy()
        tolerance[..., 0] = np.where(mask[..., 2] > 0, STOPPED_TOLERANCE, tolerance[..., 0])
        close = (np.abs(features - target) <= tolerance) | (mask == 0)
        return close.all(-1).astype(np.float32)

    @staticmethod
    def brain_input(obs, target, mask):
        """What the brain sees: its observations plus the goal."""
        return np.concatenate([obs, np.asarray(target) / SCALE, mask], axis=-1).astype(np.float32)


def sees_something(features):
    """A level laser reads something within range: there's a wall or object ahead."""
    return abs(features[3]) <= TRUST_LASER_TILT and features[2] < LASER_MAX - 0.05


def sample_goal(rng, features=None):
    """A random practice goal. 'approach' means "stop X cm from what's in front of
    you", so it's only given when something is in front (then 70% of the time,
    so it gets plenty of practice). Finding something to approach is a different
    skill (searching)."""
    others = [name for name in GOAL_TYPES if name != "approach"]
    if features is not None and sees_something(features) and rng.random() < 0.7:
        name = "approach"
    else:
        name = others[rng.integers(len(others))]
    target, mask = GOAL_TYPES[name](rng)
    return name, np.array(target, np.float32), np.array(mask, np.float32)


def load_goal_brain(run_dir, **env_overrides):
    """A trained goal brain and the environment it was trained in."""
    import json
    from pathlib import Path

    import torch

    from brain.sac import Actor
    run_dir = Path(run_dir)
    config = json.loads((run_dir / "config.json").read_text())
    settings = ({k: config[k] for k in ("stage", "memory", "randomize")}
                | {"laser": config.get("laser", True)} | env_overrides)
    env, goals = make_goal_env(**settings)
    actor = Actor(env.observation_space.shape[0] + 2 * len(FEATURES), env.action_space.shape[0])
    actor.load_state_dict(torch.load(run_dir / "brain.pt", weights_only=False)["actor"])

    def act(obs, target, mask):
        with torch.no_grad():
            x = torch.as_tensor(SensorGoals.brain_input(obs, target, mask))[None]
            return actor(x, deterministic=True)[0][0].numpy()
    return env, goals, act


def make_goal_env(stage=3, memory=4, randomize=True, laser=True):
    """Ball in a curriculum world (walls, so 'approach' goals are possible),
    with domain randomization and short-term memory from Phase 5B. Without the
    laser there are no approach goals (nothing ever reads as "in front")."""
    from envs.memory import FrameStack
    from envs.robot_env import make_ball_env
    env = make_ball_env(stage=stage, randomize=randomize, episode_seconds=EPISODE_SECONDS,
                        random_start=True, laser=laser)
    return (FrameStack(env, memory) if memory > 1 else env), SensorGoals(env.obs_names, memory)
