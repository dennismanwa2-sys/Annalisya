"""The 8-legged spider learning to walk any direction and stay up when shoved.

How the brain is built (the user's idea: one brain per leg, all the same):
  - A built-in stepping rhythm (like the rhythm circuits in an animal's spine)
    moves the feet for the commanded walk: forward/back, sideways, turning.
    Legs step in two groups of four, like a real spider.
  - ONE small leg brain, copied onto all 8 legs, adds corrections to its own
    leg's 3 servos. Each copy sees its own leg (angles, speeds, foot contact),
    its two neighbors' foot contacts, the body's tilt and spin (BNO085), the
    command, its place in the stepping rhythm and which leg it is.
  - Training gets harder as the brain gets better: first standing still, then
    slow walking, then all directions, faster, with harder and harder shoves.

Physics randomized every episode so it transfers to the real robot: foot
friction, extra weight, servo strength / stiffness / speed, sensor noise.
The world gets harder with difficulty (0..1.5): bumpy ground (4 cm at 1, 6 cm
at 1.5), slopes (18 / 27 degrees, any direction) and shoves (20 / 30 N for 0.1 s). Legs can bump
into each other, like the real robot's. Spider-life extras, likelier as it
improves: rocks/steps to climb (up to 4 cm), soft sinking soil, being dropped
(up to 20 cm, tilted up to 25 degrees) and 1-2 limp legs.
"""

import math

import mujoco
import numpy as np

from bodies.spider import COXA, FEMUR, HIP_HEIGHT, TIBIA, SpiderParams, layout, leg_ik, xml

N_LEGS = 8
DT = 0.02
SUBSTEPS = 10
RING = ["L1", "L2", "L3", "L4", "R4", "R3", "R2", "R1"]     # around the body
ACT_SCALE = 0.3            # brain corrections up to +-0.3 rad (~17 deg)
CMD_MAX = np.array([0.15, 0.10, 0.8])   # vx, vy (m/s), turn (rad/s)
STAND_HEIGHT = 0.062
HF_N, HF_R, HF_TOP = 241, 3.0, 0.07        # height map: 241 x 241 points over 6 x 6 m, up to 7 cm
OBS_LEG = 35
OBS_CRITIC = 95


class Rhythm:
    """Built-in stepping: two groups of 4 legs alternate. Feet in contact move
    against the commanded body motion; feet in the air swing to where they'll
    be useful next."""

    def __init__(self, legs, period=0.9, swing=0.45, lift=0.025, reach=0.090):
        self.legs = legs
        self.period, self.swing, self.lift = period, swing, lift
        self.neutral = np.array([(m[0] + reach * math.cos(a), m[1] + reach * math.sin(a)) for _, m, a in legs])
        groups = {"L1": 0, "R2": 0, "L3": 0, "R4": 0}
        self.offset = np.array([0.0 if name in groups else 0.5 for name, _, _ in legs])
        self.reset()

    def reset(self, phase=0.0):
        self.phase = phase
        self.d = np.zeros((len(self.legs), 2))
        self.d0 = np.zeros_like(self.d)
        self.was_up = np.zeros(len(self.legs), bool)

    def step(self, cmd):
        """Advance one control step; returns foot targets (n, 3) in the body frame
        and which legs are in the air."""
        self.phase = (self.phase + DT / self.period) % 1.0
        v, w = cmd[:2], cmd[2]
        moving = np.linalg.norm(cmd / CMD_MAX) > 0.05
        s = (self.phase - self.offset) % 1.0
        up = (s < self.swing) & moving
        stance_time = self.period * (1 - self.swing)
        feet = np.zeros((len(self.legs), 3))
        for i in range(len(self.legs)):
            p = self.neutral[i] + self.d[i]
            if up[i]:
                if not self.was_up[i]:
                    self.d0[i] = self.d[i]
                u = s[i] / self.swing
                sm = u * u * (3 - 2 * u)
                n = self.neutral[i]
                target = (v + w * np.array([-n[1], n[0]])) * stance_time / 2
                self.d[i] = self.d0[i] + (target - self.d0[i]) * sm
                z = self.lift * math.sin(math.pi * u)
            else:
                self.d[i] -= (v + w * np.array([-p[1], p[0]])) * DT
                z = 0.0
            norm = np.linalg.norm(self.d[i])
            if norm > 0.045:
                self.d[i] *= 0.045 / norm
            feet[i] = (*(self.neutral[i] + self.d[i]), z)
        self.was_up = up
        return feet, up, s


def feet_to_angles(legs, feet):
    out = np.zeros(3 * len(legs))
    for i, (_, (mx, my), a) in enumerate(legs):
        dx, dy = feet[i, 0] - mx, feet[i, 1] - my
        ca, sa = math.cos(-a), math.sin(-a)
        out[3 * i:3 * i + 3] = leg_ik(dx * ca - dy * sa, dx * sa + dy * ca, feet[i, 2] - HIP_HEIGHT)
    return out


def quat_rotate_inv(q, v):
    """World vector -> body frame for unit quaternion q = (w, x, y, z)."""
    w, x, y, z = q
    r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    return r.T @ v


class SpiderEnv:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.legs, _ = layout(N_LEGS)
        self.names = [n for n, _, _ in self.legs]
        self.angle = np.array([a for _, _, a in self.legs])
        idx = {n: i for i, n in enumerate(self.names)}
        ring = [idx[n] for n in RING]
        self.neighbors = np.zeros((N_LEGS, 2), int)
        for k, i in enumerate(ring):
            self.neighbors[i] = (ring[k - 1], ring[(k + 1) % N_LEGS])
        self.rhythm = Rhythm(self.legs)
        self.difficulty = 0.0
        self.model = None
        # Fixed test worlds (replays/evaluation): {"bumps": m, "slope": deg, "slope_dir": rad,
        # "push": newtons (every 2 s, random direction), "nominal": True for design physics}
        self.scene = None

    # ---------- episode setup ----------
    def _randomize(self):
        r = self.rng
        sc = self.scene or {}
        p = SpiderParams(legs=N_LEGS) if sc.get("nominal") else SpiderParams(legs=N_LEGS,
                         servo_torque=r.uniform(0.15, 0.22),
                         servo_speed=r.uniform(8.0, 12.0),
                         servo_kp=r.uniform(1.8, 2.8),
                         foot_friction=r.uniform(0.5, 1.2),
                         extra_mass=r.uniform(0.0, 0.10))
        self.p = p
        text = xml(p).replace('<geom contype="2" conaffinity="1" condim="3"/>',
                              '<geom contype="2" conaffinity="3" condim="3"/>')   # legs can hit each other
        text = text.replace("</worldbody>", "</worldbody>\n  <contact>" + "".join(
            f'<exclude body1="body" body2="hip_{n}"/><exclude body1="body" body2="femur_{n}"/>' for n in self.names) + "</contact>")
        text = text.replace(
            '<geom name="floor" type="plane" size="20 20 0.1"',
            f'<geom name="floor" type="hfield" hfield="ground"')
        text = text.replace("<worldbody>", f'<asset><hfield name="ground" nrow="{HF_N}" ncol="{HF_N}" '
                            f'size="{HF_R} {HF_R} {HF_TOP} 0.05"/></asset>\n  <worldbody>', 1)
        self.height = self._make_ground()
        text = text.replace('<body name="body"', self._rocks() + '\n    <body name="body"', 1)
        self.model = mujoco.MjModel.from_xml_string(text)
        self.model.hfield_data[:] = (self.height / HF_TOP).ravel()
        self._extras()
        # a slope = tilting gravity; up to 12 degrees, any direction
        tilt = math.radians(18) * self.difficulty * r.uniform(0, 1) if r.random() < 0.7 else 0.0
        ang = r.uniform(0, 2 * math.pi)
        if "slope" in sc:
            tilt, ang = math.radians(sc["slope"]), sc.get("slope_dir", 0.0)
        self.model.opt.gravity[:] = 9.81 * np.array([math.sin(tilt) * math.cos(ang), math.sin(tilt) * math.sin(ang), -math.cos(tilt)])
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.jq = np.array([m.jnt_qposadr[m.actuator_trnid[i, 0]] for i in range(m.nu)])
        self.jv = np.array([m.jnt_dofadr[m.actuator_trnid[i, 0]] for i in range(m.nu)])
        self.lo = np.radians([-60, -80, -150] * N_LEGS)
        self.hi = np.radians([60, 90, 20] * N_LEGS)
        self.foot_ids = np.array([m.geom(f"foot_{n}").id for n in self.names])
        # any part of a lower leg touching the floor counts as that foot being down
        self.leg_of_geom = {g: i for i, n in enumerate(self.names)
                            for g in range(m.ngeom) if m.geom_bodyid[g] == m.body(f"tibia_{n}").id}
        self.body_geom = m.body("body").geomadr[0]
        self.floor = m.geom("floor").id
        self.body_id = m.body("body").id
        self.obs_noise = r.uniform(0.5, 1.5)
        self.world_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] == 0}

    def _chance(self, key, p):
        """Random spider-life extras get likelier with difficulty; test scenes ask for them explicitly."""
        if self.scene is not None:
            return bool(self.scene.get(key))
        return self.rng.random() < p * self.difficulty

    def _rocks(self):
        """Rocks and steps to climb over: up to 4 cm tall, 8-30 cm wide."""
        r = self.rng
        if not self._chance("rocks", 0.6):
            return ""
        out = []
        for k in range(10):
            dist, ang = r.uniform(0.25, 1.6), r.uniform(0, 2 * math.pi)
            x, y = dist * math.cos(ang), dist * math.sin(ang)
            h = r.uniform(0.01, 0.04) * (max(self.difficulty, 0.5) if self.scene is None else 1.0)
            sx, sy = r.uniform(0.04, 0.15), r.uniform(0.04, 0.15)
            z = self.ground_at(x, y) + h / 2 - 0.01
            out.append(f'<geom name="rock{k}" type="box" pos="{x:.3f} {y:.3f} {z:.3f}" size="{sx:.3f} {sy:.3f} {h / 2 + 0.01:.3f}" '
                       f'euler="0 0 {r.uniform(0, 180):.0f}" contype="1" conaffinity="1" rgba=".55 .5 .45 1"/>')
        return "".join(out)

    def _extras(self):
        """Soft sinking soil, and legs that have gone limp (spiders walk on with missing legs)."""
        m, r = self.model, self.rng
        floor = m.geom("floor").id
        if self._chance("soft", 0.3):
            m.geom_solref[floor] = [r.uniform(0.04, 0.065), 1.0]    # slower contact = feet sink in (up to ~5 mm)
            m.geom_solmix[floor] = 10.0
            m.geom_friction[floor, 0] = r.uniform(0.4, 0.8)
        self.lame = []
        if self._chance("lame", 0.2):
            self.lame = list(r.choice(N_LEGS, size=int(r.integers(1, 3)), replace=False))
            for i in self.lame:
                m.actuator_forcerange[3 * i:3 * i + 3] *= 0.1

    def _make_ground(self):
        """Smooth random bumps (about 20 cm apart), taller as training goes on."""
        r = self.rng
        amp = 0.04 * self.difficulty * r.uniform(0.3, 1.0) if r.random() < 0.8 else 0.0
        if self.scene and "bumps" in self.scene:
            amp = self.scene["bumps"]
        coarse = r.normal(0, 1, (31, 31))
        x = np.linspace(0, 30, HF_N)
        i0 = np.minimum(x.astype(int), 29)
        f = x - i0
        rows = coarse[i0] * (1 - f)[:, None] + coarse[i0 + 1] * f[:, None]
        h = rows[:, i0] * (1 - f)[None, :] + rows[:, i0 + 1] * f[None, :]
        h = (h - h.min()) / (h.max() - h.min() + 1e-9) * amp
        return np.clip(h, 0, HF_TOP)

    def ground_at(self, x, y):
        """Ground height under (x, y), from the height map."""
        u = (np.clip(x, -HF_R, HF_R) + HF_R) / (2 * HF_R) * (HF_N - 1)
        v = (np.clip(y, -HF_R, HF_R) + HF_R) / (2 * HF_R) * (HF_N - 1)
        i, j = min(int(v), HF_N - 2), min(int(u), HF_N - 2)
        a, b = v - i, u - j
        h = self.height
        return ((h[i, j] * (1 - b) + h[i, j + 1] * b) * (1 - a) + (h[i + 1, j] * (1 - b) + h[i + 1, j + 1] * b) * a)

    def _sample_command(self):
        r, d = self.rng, self.difficulty
        if r.random() < 0.15:
            return np.zeros(3)
        scale = min(1.0, 0.25 + 0.75 * d)    # speeds stay within what the legs can do
        cmd = r.uniform(-1, 1, 3) * CMD_MAX * scale
        # early on mostly forward; later everything
        if r.random() > d:
            cmd[1] *= 0.3
            cmd[2] *= 0.3
            cmd[0] = abs(cmd[0])
        return cmd

    def reset(self):
        self._randomize()
        self.rhythm.reset(self.rng.uniform())
        self.cmd = self._sample_command()
        self.t = 0
        self.next_cmd = int(self.rng.uniform(150, 250))
        self.next_push = int(self.rng.uniform(50, 150))
        self.push_left = 0
        self.push_force = np.zeros(3)
        feet, self.up, self.s = self.rhythm.step(np.zeros(3))
        self.base = feet_to_angles(self.legs, feet)
        d = self.data
        d.qpos[2] = HIP_HEIGHT + 0.004 + max(self.ground_at(dx, dy) for dx in (-0.15, 0, 0.15) for dy in (-0.15, 0, 0.15))
        d.qpos[self.jq] = self.base
        d.ctrl[:] = self.base
        if self._chance("drop", 0.25):
            # dropped from up to 20 cm, tilted up to 25 degrees: land on the feet
            h = self.scene.get("drop", 0.15) if self.scene else self.rng.uniform(0.05, 0.20)
            d.qpos[2] += h
            roll, pitch = self.rng.uniform(-1, 1, 2) * math.radians(25)
            cr, sr, cp, sp = math.cos(roll / 2), math.sin(roll / 2), math.cos(pitch / 2), math.sin(pitch / 2)
            d.qpos[3:7] = [cr * cp, sr * cp, cr * sp, -sr * sp]
            mujoco.mj_forward(self.model, d)
        else:
            mujoco.mj_forward(self.model, d)
            for _ in range(25):                   # settle onto the feet
                mujoco.mj_step(self.model, d)
        self.last_act = np.zeros((N_LEGS, 3))
        self.contacts = self._contacts()
        self.v_avg = np.zeros(3)      # body speed and turn rate, averaged over ~0.2 s
        return self._obs()

    # ---------- sensing ----------
    def _contacts(self):
        d = self.data
        c = np.zeros(N_LEGS)
        self.body_hit = False
        for k in range(d.ncon):
            g1, g2 = d.contact[k].geom1, d.contact[k].geom2
            other = g2 if g1 in self.world_geoms else g1 if g2 in self.world_geoms else -1
            if other < 0 or other in self.world_geoms:
                continue
            if other in self.leg_of_geom:
                c[self.leg_of_geom[other]] = 1.0
            elif other == self.body_geom:
                self.body_hit = True        # the body itself is on the floor: fallen
        return c

    def _body_state(self):
        d = self.data
        q = d.qpos[3:7]
        g = self.model.opt.gravity
        grav = quat_rotate_inv(q, g / np.linalg.norm(g))     # what the BNO085 feels (slopes included)
        angvel = d.qvel[3:6].copy()                        # body frame for a freejoint
        linvel = quat_rotate_inv(q, d.qvel[0:3])
        return grav, angvel, linvel

    def _obs(self):
        d, r = self.data, self.rng
        grav, angvel, linvel = self._body_state()
        noise = self.obs_noise
        q = d.qpos[self.jq] + r.normal(0, 0.01 * noise, 3 * N_LEGS)
        dq = d.qvel[self.jv] + r.normal(0, 0.1 * noise, 3 * N_LEGS)
        g_n = grav + r.normal(0, 0.02 * noise, 3)
        w_n = angvel + r.normal(0, 0.03 * noise, 3)
        cmd_n = self.cmd / CMD_MAX
        leg_obs = np.zeros((N_LEGS, OBS_LEG), np.float32)
        for i in range(N_LEGS):
            a = self.angle[i]
            ca, sa = math.cos(-a), math.sin(-a)
            rot = lambda v: (v[0] * ca - v[1] * sa, v[0] * sa + v[1] * ca)  # noqa: E731
            j = slice(3 * i, 3 * i + 3)
            onehot = np.zeros(N_LEGS)
            onehot[i] = 1
            ph = 2 * math.pi * self.s[i]
            leg_obs[i] = np.concatenate([
                onehot, [math.sin(ph), math.cos(ph), float(self.up[i])],
                q[j], self.base[j], dq[j] * 0.1, self.last_act[i],
                [self.contacts[i]], self.contacts[self.neighbors[i]],
                [*rot(g_n[:2]), g_n[2]], [*rot(w_n[:2]), w_n[2]],
                [*rot(cmd_n[:2]), cmd_n[2]]])
        ph = 2 * math.pi * self.rhythm.phase
        critic = np.concatenate([
            d.qpos[self.jq], d.qvel[self.jv] * 0.1, self.contacts, grav, angvel * 0.25, linvel / 0.15,
            [(d.qpos[2] - self.ground_at(d.qpos[0], d.qpos[1]) - STAND_HEIGHT) * 20], cmd_n, [math.sin(ph), math.cos(ph)], self.last_act.ravel()]).astype(np.float32)
        return leg_obs, critic

    # ---------- step ----------
    def step(self, action):
        """action: (8, 3) in -1..1. Returns obs, reward, done, info."""
        action = np.clip(action, -1, 1)
        feet, self.up, self.s = self.rhythm.step(self.cmd)
        self.base = feet_to_angles(self.legs, feet)
        target = np.clip(self.base + ACT_SCALE * action.ravel(), self.lo, self.hi)
        d = self.data
        d.ctrl[:] = target
        # shoves: harder as training goes on
        self.t += 1
        if self.t >= self.next_push:
            fmax = 20.0 * self.difficulty
            ang = self.rng.uniform(0, 2 * math.pi)
            f = self.rng.uniform(0.3, 1.0) * fmax
            if self.scene and "push" in self.scene:
                f = self.scene["push"]
            self.push_force = np.array([f * math.cos(ang), f * math.sin(ang), self.rng.uniform(-0.3, 0.3) * f])
            self.push_left = 5
            self.next_push = self.t + (100 if self.scene and "push" in self.scene else int(self.rng.uniform(75, 200)))
        d.xfrc_applied[self.body_id, :3] = self.push_force if self.push_left > 0 else 0.0
        self.push_left -= 1
        for _ in range(SUBSTEPS):
            mujoco.mj_step(self.model, d)
        self.contacts = self._contacts()
        if self.t >= self.next_cmd:
            self.cmd = self._sample_command()
            self.next_cmd = self.t + int(self.rng.uniform(150, 250))

        grav, angvel, linvel = self._body_state()
        z = d.qpos[2] - self.ground_at(d.qpos[0], d.qpos[1])
        # Judge speed and turning averaged over ~0.2 s: the body jiggles every
        # step, and what matters is where it is going.
        self.v_avg += (1 - math.exp(-DT / 0.2)) * (np.array([linvel[0], linvel[1], angvel[2]]) - self.v_avg)
        err_v = np.sum((self.cmd[:2] - self.v_avg[:2]) ** 2)
        err_w = (self.cmd[2] - self.v_avg[2]) ** 2
        torque = np.sum((d.actuator_force / self.p.servo_torque) ** 2) / (3 * N_LEGS)
        rate = np.sum((action - self.last_act) ** 2) / (3 * N_LEGS)
        tilt = grav[0] ** 2 + grav[1] ** 2
        reward = (1.0 * math.exp(-err_v / 0.0025) + 0.5 * math.exp(-err_w / 0.09)
                  - 2.0 * tilt - 200 * (z - STAND_HEIGHT) ** 2 - 0.3 * rate - 0.2 * torque + 0.2)
        fell = z < 0.03 or grav[2] > -0.5 or self.body_hit
        if fell:
            reward -= 5.0
        self.last_act = action.reshape(N_LEGS, 3)
        info = {"err_v": math.sqrt(err_v), "err_w": math.sqrt(err_w), "fell": fell, "tilt": math.sqrt(tilt)}
        return self._obs(), reward, fell, info
