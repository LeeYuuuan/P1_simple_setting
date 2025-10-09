import torch
import numpy as np
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from agent_sac_diffusion import DiffusionSACAgent
from replay_buffer import ReplayBuffer
from env import CollectDataEnv  # 你的环境类
import matplotlib.pyplot as plt
from config import UAVGenCfg, UserGenCfg, GridCfg, AirshipCfg
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---- 初始化环境和 Agent ----
env = CollectDataEnv()
state_dim = env.obs_dim
action_dim = env.act_dim

agent = DiffusionSACAgent(state_dim, action_dim, device=DEVICE)
buffer = ReplayBuffer(capacity=20000, state_dim=state_dim, action_dim=action_dim)

MAX_EPISODES = 200
MAX_STEPS = 50
BATCH = 64
WARMUP = 500

episode_rewards = []
print("🚀 Start training Diffusion-SAC...")

for ep in range(1, MAX_EPISODES + 1):
    # ✅ 正确解包 reset
    s, _ = env.reset(user_cfg=UserGenCfg(),
                     uav_cfg=UAVGenCfg(),
                     grid_cfg=GridCfg(),
                     as_cfg=AirshipCfg())
    ep_reward = 0
    done = False

    for t in range(MAX_STEPS):
        a = agent.select_action(s)          # (action_dim,)
        s2, r, done, info = env.step(a)     # env 内部已兼容 1D/2D
        buffer.add(s, a, r, s2, done)
        s = s2
        ep_reward += r

        if len(buffer) > WARMUP:
            logs = agent.update(buffer, batch_size=BATCH)

        if done:
            break

    episode_rewards.append(ep_reward)

    if ep % 10 == 0:
        avg_r = np.mean(episode_rewards[-10:])
        print(f"Episode {ep:04d} | AvgReward(10ep): {avg_r:.2f}")

        #  测试推理 & 渲染：同样解包 reset，并用正确的 render 调用
        s_test, _ = env.reset(user_cfg=UserGenCfg(),
                              uav_cfg=UAVGenCfg(),
                              grid_cfg=GridCfg(),
                              as_cfg=AirshipCfg())
        done = False
        while not done:
            a_test = agent.select_action(s_test)
            s_test, r_test, done, _ = env.step(a_test)
        env.render()    # render 接口本身不收 title/show
        plt.show()

# ---- 绘制 Reward 曲线 ----
plt.plot(episode_rewards)
plt.xlabel("Episode")
plt.ylabel("Reward")
plt.title("Episode Reward (Diffusion SAC)")
plt.show()
