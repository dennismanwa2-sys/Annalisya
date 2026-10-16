"""DRAFT: spring-plunger jump test (a latch holds a compressed spring under the body;
releasing it launches the spider). Quick sweep is still inconsistent; being fixed.

    python -m scripts.jump_prototype
"""
import math, mujoco, numpy as np
from bodies.spider import SpiderParams, xml, Walker
def jump(k, stroke=0.04, legs_push=False):
    p = SpiderParams(legs=8)
    text = xml(p)
    plunger = f'''
      <body name="plunger" pos="0 0 -0.012">
        <joint name="pl" type="slide" axis="0 0 1" range="{-stroke} 0" stiffness="{k}" springref="{-stroke - 0.02}" damping="0.05" limited="true" solreflimit="0.004 1"/>
        <geom type="cylinder" fromto="0 0 0 0 0 -0.045" size="0.004" mass="0.02" rgba=".8 .2 .2 1"/>
        <geom name="padfoot" type="cylinder" fromto="0 0 -0.045 0 0 -0.049" size="0.015" mass="0.005" rgba=".2 .2 .2 1"/>
      </body>'''
    text = text.replace('<site name="imu"/>', '<site name="imu"/>' + plunger, 1)
    text = text.replace("</actuator>", '<position name="latch" joint="pl" kp="20000" forcerange="-300 300" forcelimited="true"/></actuator>')
    m = mujoco.MjModel.from_xml_string(text); d = mujoco.MjData(m)
    w = Walker(p); stand = w.command(0.0)
    nu = m.nu - 1
    for i in range(nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i, 0]]] = stand[i]
    d.ctrl[:nu] = stand; d.ctrl[nu] = 0.0
    for _ in range(1000): mujoco.mj_step(m, d)          # stand 2 s, latch holds plunger up (compressed)
    z0 = d.qpos[2]; peak = z0; air = 0.0
    m.actuator_gainprm[nu, 0] = 0; m.actuator_biasprm[nu, 1] = 0    # release the latch
    if legs_push:
        for i in range(8): d.ctrl[3 * i + 1] -= 0.6; d.ctrl[3 * i + 2] += 0.3
    feet = [m.geom(f"foot_{n}").id for n, _, _ in w.legs] + [m.geom("padfoot").id]
    for k_ in range(1500):
        mujoco.mj_step(m, d)
        peak = max(peak, d.qpos[2])
        touching = any(d.contact[c].geom1 in feet or d.contact[c].geom2 in feet for c in range(d.ncon))
        if not touching: air += m.opt.timestep
    E = 0.5 * k * ((stroke + 0.02) ** 2 - 0.02 ** 2)
    return (peak - z0) * 100, air, E, k * (stroke + 0.02)
if __name__ == "__main__":
  for k in (300, 600, 900, 1200, 1500, 2000):
      h, air, E, F = jump(k)
      print(f"spring {k:5d} N/m (hold force {F:4.0f} N, stores {E:.2f} J): body rises {h:4.1f} cm, airborne {air:.2f} s")
