# agent_sac_diffusion.py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from diffusion_actor_wrapper import DiffusionActorWrapper


def apply_init_(m, gain=1.0):
    import torch.nn as nn
    if isinstance(m, nn.Linear):
        nn.init.orthogonal_(m.weight, gain=gain)
        if m.bias is not None:
            nn.init.zeros_(m.bias)

# ------------------------------
# Critic Network
# ------------------------------
class QNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, state, action):
        x = torch.cat([state, action], dim=-1)
        return self.net(x)  # (B,1)

# ------------------------------
# SAC Agent with Diffusion Actor
# ------------------------------
class DiffusionSACAgent:
    def __init__(
        self,
        state_dim,
        action_dim,
        device="cpu",
        actor_lr=3e-4,
        critic_lr=3e-4,
        tau=0.005,
        gamma=0.99,
        alpha=0.2,
        max_move: float = 100.0,          # 每步最大位移，用于输出尺度映射
    ):
        self.device = device
        self.gamma = gamma
        self.tau = tau
        self.alpha = alpha
        self.max_move = float(max_move)

        # ---- Actor: Diffusion Model ----
        self.actor = DiffusionActorWrapper(state_dim, action_dim).to(device)

        # ---- Critics ----
        self.q1 = QNetwork(state_dim, action_dim).to(device)
        self.q2 = QNetwork(state_dim, action_dim).to(device)
        self.q1_target = QNetwork(state_dim, action_dim).to(device)
        self.q2_target = QNetwork(state_dim, action_dim).to(device)
        self.q1_target.load_state_dict(self.q1.state_dict())
        self.q2_target.load_state_dict(self.q2.state_dict())

        # ---- Optimizers ----
        self.actor_opt = Adam(self.actor.parameters(), lr=actor_lr)
        self.q1_opt = Adam(self.q1.parameters(), lr=critic_lr)
        self.q2_opt = Adam(self.q2.parameters(), lr=critic_lr)

        self.actor.apply(lambda m: apply_init_(m, gain=0.8))
        self.q1.apply(apply_init_)
        self.q2.apply(apply_init_)
        self.q1_target.apply(apply_init_)
        self.q2_target.apply(apply_init_)
    # --------------------------------
    # unified action mapping: diffusion -> tanh -> scale to [-max_move, +max_move]
    # --------------------------------
    @torch.no_grad()
    def _policy_action_tensor(self, state_t: torch.Tensor) -> torch.Tensor:
        a = self.actor(state_t)                 # (B,A) unconstrained
        a = torch.tanh(a) * self.max_move       # scale to position delta
        return a

    @torch.no_grad()
    def select_action(self, state):
        # tuple(obs, info) -> obs
        if isinstance(state, tuple):
            state = state[0]

        # list -> concat
        if isinstance(state, list):
            state = [np.asarray(x).flatten() for x in state]
            state = np.concatenate(state, axis=0)

        if isinstance(state, np.ndarray):
            s = torch.from_numpy(state).float().to(self.device)
        elif isinstance(state, torch.Tensor):
            s = state.float().to(self.device)
        else:
            s = torch.tensor(state, dtype=torch.float32, device=self.device)

        if s.ndim == 1:
            s = s.unsqueeze(0)

        a = self._policy_action_tensor(s)
        return a.cpu().numpy()[0]

    # --------------------------------
    # Update Step
    # --------------------------------
    def update(self, replay_buffer, batch_size=64):
        state, action, reward, next_state, done = replay_buffer.sample(batch_size)

        # to torch
        state = torch.as_tensor(state, dtype=torch.float32, device=self.device)          # (B, S)
        next_state = torch.as_tensor(next_state, dtype=torch.float32, device=self.device)# (B, S)
        action = torch.as_tensor(action, dtype=torch.float32, device=self.device)        # (B, A)
        reward = torch.as_tensor(reward, dtype=torch.float32, device=self.device).view(-1, 1) # (B,1)
        done = torch.as_tensor(done, dtype=torch.float32, device=self.device).view(-1, 1)     # (B,1)

        # ---- Q loss ----
        with torch.no_grad():
            next_action = self._policy_action_tensor(next_state)                 # (B,A)
            q1_next = self.q1_target(next_state, next_action)                    # (B,1)
            q2_next = self.q2_target(next_state, next_action)                    # (B,1)
            q_min = torch.min(q1_next, q2_next)                                  # (B,1)
            q_target = reward + self.gamma * (1.0 - done) * q_min                # (B,1)

        q1_pred = self.q1(state, action)                                         # (B,1)
        q2_pred = self.q2(state, action)                                         # (B,1)
        q_loss = F.mse_loss(q1_pred, q_target) + F.mse_loss(q2_pred, q_target)

        self.q1_opt.zero_grad()
        self.q2_opt.zero_grad()
        q_loss.backward()
        self.q1_opt.step()
        self.q2_opt.step()

        # ---- Actor loss (denoising objective) ----
        a_loss = self.actor.loss(action, state)
        self.actor_opt.zero_grad()
        a_loss.backward()
        self.actor_opt.step()

        # ---- Soft update targets ----
        with torch.no_grad():
            for tp, sp in zip(self.q1_target.parameters(), self.q1.parameters()):
                tp.data.mul_(1 - self.tau).add_(self.tau * sp.data)
            for tp, sp in zip(self.q2_target.parameters(), self.q2.parameters()):
                tp.data.mul_(1 - self.tau).add_(self.tau * sp.data)

        return {"q_loss": float(q_loss.item()), "actor_loss": float(a_loss.item())}
