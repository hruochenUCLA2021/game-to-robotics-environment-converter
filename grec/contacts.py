"""Step-level Go2 contact screening. Preserve the first opposing pair and its source geometry IDs.
The threshold detects a specific solver symptom and has no hardware safety interpretation.
"""

import json
import numpy as np
import mujoco as mj


class Monitor:
    def __init__(self, sim):
        self.m, self.d = sim.m, sim.d
        self.feet = {self.m.geom(k).id: k for k in ["FL", "FR", "RL", "RR"]}
        self.weight = float(self.m.body_mass.sum() * 9.81)
        self.reset()

    def reset(self):
        self.stats = []
        self.first = None
        self.contact_pair = None

    def record(self):
        d = self.d
        f = np.zeros(6)
        load = 0.0
        support = 0.0
        peak = 0.0
        depth = 0.0
        flipped = False
        seen = {}
        for j, c in enumerate(d.contact):
            g1, g2 = map(int, c.geom)
            if g1 in self.feet:
                foot = g1
                sgn = -1.0
            elif g2 in self.feet:
                foot = g2
                sgn = 1.0
            else:
                continue
            mj.mj_contactForce(self.m, d, j, f)
            load += f[0]
            peak = max(peak, f[0])
            depth = max(depth, -c.dist)
            normal = sgn * c.frame[:3]
            support += sgn * (c.frame.reshape(3, 3)[:, 2] @ f[:3])
            if f[0] > 10 * self.weight:
                other_id = g1 if foot == g2 else g2
                info = dict(
                    geometry=self.m.geom(other_id).name,
                    position=c.pos.copy(),
                    inward_normal=normal.copy(),
                    normal_N=float(f[0]),
                    depth_mm=-1000 * float(c.dist),
                )
                for other in seen.get(foot, []):
                    cosine = float(normal @ other["inward_normal"])
                    if cosine >= -0.95:
                        continue
                    flipped = True
                    if self.first is None:
                        self.first = [
                            round(d.time, 5),
                            self.feet[foot],
                            float(f[0]),
                            *map(float, c.pos),
                        ]
                        self.contact_pair = dict(
                            time_s=round(d.time, 5),
                            foot=self.feet[foot],
                            cosine=cosine,
                            center=d.geom_xpos[foot].copy(),
                            pair=[other, info],
                        )
                seen.setdefault(foot, []).append(info)
        self.stats.append((load, support, peak, depth, flipped))

    def summary(self):
        x = np.asarray(self.stats)
        return dict(
            steps=len(x),
            peak_normal_N=float(x[:, 2].max()),
            peak_load_N=float(x[:, 0].max()),
            mean_vertical_N=float(x[:, 1].mean()),
            max_penetration_mm=float(x[:, 3].max() * 1000),
            opposed_steps=int(x[:, 4].sum()),
            steps_over_10BW=int((x[:, 2] > 10 * self.weight).sum()),
            first=self.first,
            first_contact_pair=json.loads(
                json.dumps(self.contact_pair, default=lambda a: a.tolist())
            ),
            weight_N=self.weight,
        )
