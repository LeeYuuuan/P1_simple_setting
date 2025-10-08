# actor_diffusion.py
import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================
# Embeddings & Blocks
# =========================
class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: (B,) integer timesteps
        half = self.dim // 2
        freqs = torch.exp(
            torch.arange(half, device=t.device, dtype=torch.float32) * (-math.log(10000.0) / max(1, half - 1))
        )
        args = t.float()[:, None] * freqs[None, :]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if emb.shape[-1] < self.dim:
            emb = F.pad(emb, (0, self.dim - emb.shape[-1]))
        return emb  # (B, dim)


class CrossAttention(nn.Module):
    """Multi-head cross-attention: queries = action tokens, keys/values = state tokens."""
    def __init__(self, dim: int, num_heads: int = 4, attn_drop: float = 0.0, proj_drop: float = 0.0):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, q_tokens: torch.Tensor, kv_tokens: torch.Tensor) -> torch.Tensor:
        # q_tokens: (B,Lq,D), kv_tokens: (B,Lk,D)
        B, Lq, D = q_tokens.shape
        Lk = kv_tokens.shape[1]
        q = self.q(q_tokens).view(B, Lq, self.num_heads, self.head_dim).transpose(1, 2)   # (B,h,Lq,d)
        k = self.k(kv_tokens).view(B, Lk, self.num_heads, self.head_dim).transpose(1, 2)  # (B,h,Lk,d)
        v = self.v(kv_tokens).view(B, Lk, self.num_heads, self.head_dim).transpose(1, 2)  # (B,h,Lk,d)
        attn = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))               # (B,h,Lq,Lk)
        attn = self.attn_drop(attn.softmax(dim=-1))
        out = (attn @ v).transpose(1, 2).contiguous().view(B, Lq, D)                      # (B,Lq,D)
        out = self.proj(out)
        return self.proj_drop(out)


class FiLM(nn.Module):
    """Feature-wise Linear Modulation."""
    def __init__(self, cond_dim: int, feat_dim: int):
        super().__init__()
        self.to_affine = nn.Linear(cond_dim, feat_dim * 2)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # x: (B,L,D), cond: (B,D) -> scale & shift per channel
        gamma, beta = self.to_affine(cond).chunk(2, dim=-1)  # (B,D)
        return x * (1 + gamma[:, None, :]) + beta[:, None, :]


# =========================
# Denoiser Network (MLP + Cross-Attn)
# =========================
@dataclass
class DenoiserCfg:
    action_dim: int
    state_dim: int
    token_dim: int = 128
    hidden_dim: int = 256
    n_layers: int = 4
    n_heads: int = 4
    time_emb_dim: int = 128
    n_state_tokens: int = 8  # represent state as this many tokens


class DenoiserMLP(nn.Module):
    """
    纯全连接去噪网络，带时间嵌入和 Cross-Attention 条件注入。
    输入: x_t (B,A), t_idx (B,), state (B,S)
    输出: eps (B,A)
    """
    def __init__(self, cfg: DenoiserCfg):
        super().__init__()
        self.cfg = cfg
        D = cfg.token_dim
        A = cfg.action_dim
        Lc = cfg.n_state_tokens

        # tokenizers
        self.action_to_tokens = nn.Linear(A, A * D, bias=True)
        self.tokens_to_action = nn.Linear(A * D, A, bias=True)
        self.state_to_tokens = nn.Linear(cfg.state_dim, Lc * D, bias=True)

        # time embedding -> D
        self.time_emb = SinusoidalTimeEmbedding(cfg.time_emb_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(cfg.time_emb_dim, D), nn.GELU(),
            nn.Linear(D, D)
        )

        # backbone
        self.mlp_blocks = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(D),
                nn.Linear(D, cfg.hidden_dim),
                nn.GELU(),
                nn.Linear(cfg.hidden_dim, D)
            )
            for _ in range(cfg.n_layers)
        ])
        self.cross_attn = CrossAttention(D, num_heads=cfg.n_heads)
        self.film = FiLM(cond_dim=D, feat_dim=D)
        self.out_norm = nn.LayerNorm(D)
        self.out_proj = nn.Linear(D, D)

    # helpers
    def _tokenize_action(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]; D = self.cfg.token_dim; L = self.cfg.action_dim
        tok = self.action_to_tokens(x).view(B, L, D)
        return tok

    def _detokenize_action(self, tok: torch.Tensor) -> torch.Tensor:
        B = tok.shape[0]
        return self.tokens_to_action(tok.reshape(B, -1))

    def _state_tokens(self, s: torch.Tensor) -> torch.Tensor:
        B = s.shape[0]; D = self.cfg.token_dim; Lc = self.cfg.n_state_tokens
        return self.state_to_tokens(s).view(B, Lc, D)

    def _pool_cond(self, c_tok: torch.Tensor) -> torch.Tensor:
        return c_tok.mean(dim=1)  # (B,D)

    def forward(self, x_t: torch.Tensor, t_idx: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        # embeddings
        a_tok = self._tokenize_action(x_t)         # (B,L,D)
        c_tok = self._state_tokens(state)          # (B,Lc,D)
        t_emb = self.time_mlp(self.time_emb(t_idx))# (B,D)

        # time FiLM
        a_tok = self.film(a_tok, t_emb)

        # layers: MLP + Cross-Attn + FiLM(cond)
        for block in self.mlp_blocks:
            a_tok = a_tok + block(a_tok)
            attn = self.cross_attn(F.layer_norm(a_tok, (self.cfg.token_dim,)), c_tok)
            a_tok = a_tok + attn
            a_tok = self.film(a_tok, self._pool_cond(c_tok))

        a_tok = self.out_proj(self.out_norm(a_tok))
        eps = self._detokenize_action(a_tok)       # (B,A)
        return eps


# =========================
# Conditional DDPM wrapper
# =========================
@dataclass
class DDPMCfg:
    n_diffusion_steps: int = 32
    beta_start: float = 1e-4
    beta_end: float = 2e-2
    action_low: Optional[torch.Tensor] = None
    action_high: Optional[torch.Tensor] = None


class CondDDPM(nn.Module):
    """
    条件 DDPM：封装训练损失与采样，内部持有去噪网络。
    """
    def __init__(self, denoiser: DenoiserMLP, cfg: DDPMCfg):
        super().__init__()
        self.net = denoiser
        self.cfg = cfg
        self._register_beta_schedule(cfg.n_diffusion_steps, cfg.beta_start, cfg.beta_end)

    # schedule buffers
    def _register_beta_schedule(self, T: int, beta0: float, beta1: float):
        betas = torch.linspace(beta0, beta1, T, dtype=torch.float32)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat([torch.ones(1, dtype=torch.float32), alphas_cumprod[:-1]], dim=0)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))
        self.register_buffer("sqrt_recip_alphas", torch.sqrt(1.0 / alphas))
        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        self.register_buffer("posterior_variance", torch.clamp(posterior_variance, min=1e-20))

    # training loss
    def noise_loss(self, actions: torch.Tensor, states: torch.Tensor, t_idx: Optional[torch.Tensor] = None) -> torch.Tensor:
        B = actions.shape[0]
        device = actions.device
        T = self.alphas.shape[0]
        if t_idx is None:
            t_idx = torch.randint(low=0, high=T, size=(B,), device=device)

        noise = torch.randn_like(actions)
        sqrt_ac = self.sqrt_alphas_cumprod[t_idx].unsqueeze(-1)           # (B,1)
        sqrt_om = self.sqrt_one_minus_alphas_cumprod[t_idx].unsqueeze(-1) # (B,1)
        x_t = sqrt_ac * actions + sqrt_om * noise

        eps_pred = self.net(x_t, t_idx, states)
        return F.mse_loss(eps_pred, noise)

    # sampling
    @torch.no_grad()
    def sample_action(self, states: torch.Tensor, steps: Optional[int] = None, clip: bool = True) -> torch.Tensor:
        self.eval()
        B, device = states.shape[0], states.device
        T = self.alphas.shape[0]
        S = int(steps or self.cfg.n_diffusion_steps)
        # map S steps onto [T-1..0]
        ts = torch.linspace(T - 1, 0, S, device=device).round().long()

        # start from standard Gaussian
        A = self.net.cfg.action_dim
        x_t = torch.randn(B, A, device=device)

        for t in ts:
            t_int = int(t.item())
            t_batch = torch.full((B,), t_int, device=device, dtype=torch.long)
            eps = self.net(x_t, t_batch, states)

            beta_t = self.betas[t_int]
            sqrt_one_minus_ac = self.sqrt_one_minus_alphas_cumprod[t_int]
            sqrt_recip_alpha = self.sqrt_recip_alphas[t_int]

            # mean of q(x_{t-1}|x_t, x0) with eps prediction
            mean = sqrt_recip_alpha * (x_t - beta_t / max(1e-8, sqrt_one_minus_ac) * eps)

            if t_int > 0:
                noise = torch.randn_like(x_t)
                var = self.posterior_variance[t_int]
                x_t = mean + torch.sqrt(var) * noise
            else:
                x_t = mean

        action = x_t
        if clip and (self.cfg.action_low is not None) and (self.cfg.action_high is not None):
            low = self.cfg.action_low.to(action.device)
            high = self.cfg.action_high.to(action.device)
            action = torch.clamp(action, min=low, max=high)
        return action

    # bounds helper
    def set_action_bounds(self, low: Optional[torch.Tensor], high: Optional[torch.Tensor]):
        self.cfg.action_low = low
        self.cfg.action_high = high
