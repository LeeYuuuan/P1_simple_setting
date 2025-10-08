
import numpy as np
import matplotlib.pyplot as plt
import sys

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from src.config import UserGenCfg, UAVGenCfg, GridCfg, AirshipCfg
from src.scene_generator import generate_scene

from env import CollectDataEnv

def test_scene_generator():
    rng = np.random.default_rng(42)

    # ---- Configs ----
    grid_cfg = GridCfg(world_size=(400.0, 400.0))
    user_cfg = UserGenCfg()
    uav_cfg = UAVGenCfg()
    airship_cfg = AirshipCfg(pos=(200.0, 200.0))

    # ---- Generate Scene ----
    scene = generate_scene(rng=rng, grid_cfg=grid_cfg, user_cfg=user_cfg, uav_cfg=uav_cfg, airship_cfg=airship_cfg)
    for uav in scene.uavs:
        uav.pos = rng.uniform(0, grid_cfg.world_size[0], size=2)
    # ---- Extract coordinates ----
    user_pts = scene.users_array()
    uav_pts = scene.uavs_array()
    as_xy = np.array(airship_cfg.pos)
    cov_radius = uav_cfg.cov_radius
    

def test_env():
    env = CollectDataEnv()
    env.reset(uav_cfg=UAVGenCfg(), user_cfg=UserGenCfg(), as_cfg=AirshipCfg(), grid_cfg=GridCfg())
    ax = env.scene.render(show_labels=False)
    plt.show()




test_env()