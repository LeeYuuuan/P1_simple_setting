# agent_sac_diffusion.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from diffusion_actor_wrapper import DiffusionActorWrapper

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
        return self.net(x)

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
    ):
        self.device = device
        self.gamma = gamma
        self.tau = tau
        self.alpha = alpha

        # ---- Actor: Diffusion Model ----
        self.actor = DiffusionActorWrapper(state_dim, action_dim).to(device)

        # ---- Critic Networks ----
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

    # --------------------------------
    # Sample Action
    # --------------------------------
    @torch.no_grad()
    def select_action(self, state):
        if not torch.is_tensor(state):
            state = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        action = self.actor(state)  # diffusion sampling
        return action.cpu().numpy()[0]

    # --------------------------------
    # Update Step
    # --------------------------------
    def update(self, replay_buffer, batch_size=64):
        state, action, reward, next_state, done = replay_buffer.sample(batch_size)

        state = torch.FloatTensor(state).to(self.device)
        next_state = torch.FloatTensor(next_state).to(self.device)
        action = torch.FloatTensor(action).to(self.device)
        reward = torch.FloatTensor(reward).unsqueeze(-1).to(self.device)
        done = torch.FloatTensor(done).unsqueeze(-1).to(self.device)

        # ---- Q loss ----
        with torch.no_grad():
            next_action = self.actor(next_state)
            q1_next = self.q1_target(next_state, next_action)
            q2_next = self.q2_target(next_state, next_action)
            q_target = reward + self.gamma * (1 - done) * torch.min(q1_next, q2_next)

        q1_pred = self.q1(state, action)
        q2_pred = self.q2(state, action)
        q_loss = F.mse_loss(q1_pred, q_target) + F.mse_loss(q2_pred, q_target)

        self.q1_opt.zero_grad()
        self.q2_opt.zero_grad()
        q_loss.backward()
        self.q1_opt.step()
        self.q2_opt.step()

        # ---- Actor loss ----
        # diffusion loss = noise_loss + entropy regularization
        a_loss = self.actor.loss(action, state)
        self.actor_opt.zero_grad()
        a_loss.backward()
        self.actor_opt.step()

        # ---- Soft update target critics ----
        for target, source in zip([self.q1_target, self.q2_target], [self.q1, self.q2]):
            for tp, sp in zip(target.parameters(), source.parameters()):
                tp.data.copy_(self.tau * sp.data + (1 - self.tau) * tp.data)

        return {
            "q_loss": q_loss.item(),
            "actor_loss": a_loss.item()
        }
