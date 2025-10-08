# diffusion_actor_wrapper.py
import torch
import torch.nn as nn
from actor_diffusion import DenoiserCfg, DenoiserMLP, DDPMCfg, CondDDPM

class DiffusionActorWrapper(nn.Module):

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        token_dim: int = 64,
        hidden_dim: int = 256,
        n_layers: int = 4,
        n_heads: int = 4,
        time_emb_dim: int = 64,
        n_state_tokens: int = 8,
        n_diffusion_steps: int = 32,
        beta_start: float = 1e-4,
        beta_end: float = 2e-2,
    ):
        super().__init__()


        denoiser = DenoiserMLP(DenoiserCfg(
            action_dim=action_dim,
            state_dim=state_dim,
            token_dim=token_dim,
            hidden_dim=hidden_dim,
            n_layers=n_layers,
            n_heads=n_heads,
            time_emb_dim=time_emb_dim,
            n_state_tokens=n_state_tokens,
        ))

        diffusion = CondDDPM(denoiser, DDPMCfg(
            n_diffusion_steps=n_diffusion_steps,
            beta_start=beta_start,
            beta_end=beta_end,
        ))

        self.policy = diffusion

    # ============ 训练阶段 ============
    def loss(self, actions: torch.Tensor, states: torch.Tensor) -> torch.Tensor:

        return self.policy.noise_loss(actions, states)

    # ============ 推理阶段 ============
    @torch.no_grad()
    def forward(self, states: torch.Tensor, steps: int = None) -> torch.Tensor:
 
        return self.policy.sample_action(states, steps=steps)

    # ============ 可选设置 ============
    def set_action_bounds(self, low: torch.Tensor, high: torch.Tensor):

        self.policy.set_action_bounds(low, high)
