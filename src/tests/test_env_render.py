# test_env_render.py
import numpy as np
import matplotlib.pyplot as plt
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from config import UserGenCfg, UAVGenCfg, GridCfg, AirshipCfg
from env import CollectDataEnv

def test_env_render():
    # ==== 初始化环境 ====
    env = CollectDataEnv()
    user_cfg = UserGenCfg(n_users=80, n_clusters=3)
    uav_cfg  = UAVGenCfg(n_uavs=3)
    grid_cfg = GridCfg(world_size=(400.0, 400.0))
    as_cfg   = AirshipCfg(pos=(200.0, 200.0))

    obs, _ = env.reset(user_cfg, uav_cfg, as_cfg, grid_cfg)

    # ==== 设计一条好看的轨迹 ====
    # UAV0：左上 → 中心
    # UAV1：右上 → 中心
    # UAV2：下方 → 中心
    actions = np.array([
        [ 20.0, -20.0],   # UAV0
        [-20.0, -20.0],   # UAV1
        [  0.0,  25.0]    # UAV2
    ], dtype=np.float32)

    # ==== 连续执行5步 ====
    for step in range(5):
        obs, reward, done, info = env.step(actions)
        print(f"Step {step+1}: reward={reward:.1f}, sent={info['sent_bytes_total']}")
        # 每次稍微变一下方向让轨迹更自然
        actions += np.array([[2.0, 3.0], [-2.0, 3.0], [0.0, -3.0]], dtype=np.float32)

    print(env.get_info())
    # ==== 渲染 ====
    env.render(show_users=True, show_heatmap=True)
    plt.show()

if __name__ == "__main__":
    test_env_render()
