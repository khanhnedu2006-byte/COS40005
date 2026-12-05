"""Permutation-equivariant actor-critic policies for street and waypoint PPO routing."""

from __future__ import annotations

from functools import partial
from typing import Any

import numpy as np
import torch
from gymnasium import spaces
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
from stable_baselines3.common.type_aliases import Schedule
from torch import nn


def sample_masked_action(
    model: Any,
    obs: np.ndarray,
    mask: np.ndarray,
    rng: np.random.Generator,
    *,
    temperature: float = 1.0,
) -> int:
    """Sample a valid masked discrete action deterministically seeded by ``rng``."""
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    valid = np.flatnonzero(mask)
    if len(valid) == 0:
        raise ValueError("Empty action mask")
    if len(valid) == 1:
        return int(valid[0])

    with torch.no_grad():
        obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        dist = model.policy.get_distribution(obs_t, action_masks=mask[None])
        if temperature == 1.0:
            probs_arr = dist.distribution.probs[0].cpu().numpy()
            probs = np.where(mask, np.maximum(probs_arr, 0.0), 0.0)[valid]
        else:
            logits = dist.distribution.logits[0].cpu().numpy()
            v_logits = logits[valid] / float(temperature)
            v_logits = v_logits - float(np.max(v_logits))
            probs = np.exp(v_logits)
    if not np.all(np.isfinite(probs)):
        return int(valid[0])
    total_p = float(probs.sum())
    if total_p > 0.0:
        return int(rng.choice(valid, p=probs / total_p))
    return int(valid[0])


def _masked_mean_max(h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Compute permutation-invariant masked mean and max pooling over ``dim=1``."""
    if h.shape[1] == 0:
        return h.new_zeros((h.shape[0], 2 * h.shape[2]))
    any_valid = mask.any(dim=1, keepdim=True)
    weights = mask.unsqueeze(-1).to(h.dtype)
    mean_pool = (h * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)
    neg_inf = torch.finfo(h.dtype).min
    max_pool = h.masked_fill(~mask.unsqueeze(-1), neg_inf).max(dim=1).values
    max_pool = torch.where(any_valid, max_pool, h.new_zeros((1, 1)))
    return torch.cat([mean_pool, max_pool], dim=-1)


def _compatible_heads(hidden_dim: int, requested: int) -> int:
    for heads in (requested, 4, 2, 1):
        if heads >= 1 and heads <= hidden_dim and hidden_dim % heads == 0:
            return heads
    return 1


class _StreetEdgeExtractor(nn.Module):
    """Shared per-edge actor/critic extractor equivariant to outgoing edge ordering."""

    def __init__(
        self,
        num_edges: int,
        edge_features: int,
        global_features: int,
        hidden_dim: int,
    ) -> None:
        super().__init__()
        self.num_edges = num_edges
        self.edge_features = edge_features
        self.global_features = global_features
        self.hidden_dim = hidden_dim
        self.latent_dim_pi = num_edges
        self.latent_dim_vf = hidden_dim

        in_dim = edge_features + global_features
        self.actor_edge_enc = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
        )
        self.actor_head = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

        self.critic_edge_enc = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
        )
        self.critic_head = nn.Sequential(
            nn.Linear(2 * hidden_dim + global_features, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )

    def _split(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        edge_flat = self.num_edges * self.edge_features
        edge_feats = features[:, :edge_flat].reshape(-1, self.num_edges, self.edge_features)
        global_feats = features[:, edge_flat : edge_flat + self.global_features]
        valid_mask = edge_feats[:, :, 0] > 0.5
        return edge_feats, global_feats, valid_mask

    def forward_actor(self, features: torch.Tensor) -> torch.Tensor:
        edge_feats, global_feats, valid_mask = self._split(features)
        g_exp = global_feats.unsqueeze(1).expand(-1, self.num_edges, -1)
        h_edges = self.actor_edge_enc(torch.cat([edge_feats, g_exp], dim=-1))
        ctx = _masked_mean_max(h_edges, valid_mask).unsqueeze(1).expand(-1, self.num_edges, -1)
        return self.actor_head(torch.cat([h_edges, ctx], dim=-1)).squeeze(-1)

    def forward_critic(self, features: torch.Tensor) -> torch.Tensor:
        edge_feats, global_feats, valid_mask = self._split(features)
        g_exp = global_feats.unsqueeze(1).expand(-1, self.num_edges, -1)
        h_edges = self.critic_edge_enc(torch.cat([edge_feats, g_exp], dim=-1))
        pooled = _masked_mean_max(h_edges, valid_mask)
        return self.critic_head(torch.cat([pooled, global_feats], dim=-1))

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.forward_actor(features), self.forward_critic(features)

    def init_output_heads(self, init_fn: Any) -> None:
        init_fn(self.actor_head[-1], gain=0.01)


class StreetEdgePolicy(MaskableActorCriticPolicy):
    """Permutation-equivariant ``MaskableActorCriticPolicy`` for street-level routing."""

    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Space,
        lr_schedule: Schedule,
        *,
        hidden_dim: int = 128,
        edge_features: int = 13,
        global_features: int = 13,
        **kwargs: Any,
    ) -> None:
        self.hidden_dim = int(hidden_dim)
        self.edge_features = int(edge_features)
        self.global_features = int(global_features)
        kwargs.setdefault("share_features_extractor", True)
        super().__init__(observation_space, action_space, lr_schedule, **kwargs)

    def _get_constructor_parameters(self) -> dict[str, Any]:
        data = super()._get_constructor_parameters()
        data.update(
            hidden_dim=self.hidden_dim,
            edge_features=self.edge_features,
            global_features=self.global_features,
        )
        return data

    def _build_mlp_extractor(self) -> None:
        assert isinstance(self.action_space, spaces.Discrete)
        self.mlp_extractor = _StreetEdgeExtractor(
            num_edges=int(self.action_space.n),
            edge_features=self.edge_features,
            global_features=self.global_features,
            hidden_dim=self.hidden_dim,
        )

    def _build(self, lr_schedule: Schedule) -> None:
        self._build_mlp_extractor()
        self.action_net = nn.Identity()
        self.value_net = nn.Linear(self.mlp_extractor.latent_dim_vf, 1)
        if self.ortho_init:
            self.mlp_extractor.apply(partial(self.init_weights, gain=np.sqrt(2)))
            self.mlp_extractor.init_output_heads(self.init_weights)
            self.value_net.apply(partial(self.init_weights, gain=1.0))
        self.optimizer = self.optimizer_class(
            self.parameters(),
            lr=lr_schedule(1),
            **self.optimizer_kwargs,
        )

    def actor_parameters(self) -> list[nn.Parameter]:
        """Return parameters belonging strictly to the actor tower."""
        return [
            *self.mlp_extractor.actor_edge_enc.parameters(),
            *self.mlp_extractor.actor_head.parameters(),
        ]

    def critic_parameters(self) -> list[nn.Parameter]:
        """Return parameters belonging strictly to the critic tower."""
        return [
            *self.mlp_extractor.critic_edge_enc.parameters(),
            *self.mlp_extractor.critic_head.parameters(),
            *self.value_net.parameters(),
        ]


class _WaypointAttentionExtractor(nn.Module):
    """Shared candidate encoder + self-attention actor/critic for waypoint routing."""

    def __init__(
        self,
        n_poi: int,
        cand_features: int,
        global_features: int,
        hidden_dim: int,
        num_heads: int,
        *,
        use_pairwise_bias: bool = False,
    ) -> None:
        super().__init__()
        self.n_poi = n_poi
        self.cand_features = cand_features
        self.global_features = global_features
        self.hidden_dim = hidden_dim
        self.num_heads = _compatible_heads(hidden_dim, num_heads)
        self.use_pairwise_bias = bool(use_pairwise_bias)
        self.latent_dim_pi = n_poi + 1
        self.latent_dim_vf = hidden_dim

        in_dim = cand_features + global_features
        self.actor_cand_enc = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
        )
        self.actor_attn = nn.MultiheadAttention(
            hidden_dim, self.num_heads, batch_first=True
        )
        if self.use_pairwise_bias:
            self.actor_pair_bias = nn.Sequential(
                nn.Linear(1, self.num_heads),
                nn.Tanh(),
                nn.Linear(self.num_heads, self.num_heads),
            )
        self.actor_norm1 = nn.LayerNorm(hidden_dim)
        self.actor_ffn = nn.Sequential(
            nn.Linear(hidden_dim, 2 * hidden_dim),
            nn.Tanh(),
            nn.Linear(2 * hidden_dim, hidden_dim),
        )
        self.actor_norm2 = nn.LayerNorm(hidden_dim)
        self.actor_poi_head = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        self.actor_finish_head = nn.Sequential(
            nn.Linear(2 * hidden_dim + global_features, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

        self.critic_cand_enc = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
        )
        self.critic_head = nn.Sequential(
            nn.Linear(2 * hidden_dim + global_features, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )

    def _split(
        self, features: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        cand_flat = self.n_poi * self.cand_features
        cand_feats = features[:, :cand_flat].reshape(-1, self.n_poi, self.cand_features)
        global_feats = features[:, cand_flat : cand_flat + self.global_features]
        pair_feats: torch.Tensor | None = None
        if self.use_pairwise_bias:
            pair_start = cand_flat + self.global_features
            pair_feats = features[
                :, pair_start : pair_start + self.n_poi * self.n_poi
            ].reshape(-1, self.n_poi, self.n_poi)
        feasible_mask = cand_feats[:, :, 0] > 0.5
        uncollected_mask = cand_feats[:, :, 1] < 0.5
        return cand_feats, global_feats, feasible_mask, uncollected_mask, pair_feats

    def forward_actor(self, features: torch.Tensor) -> torch.Tensor:
        cand_feats, global_feats, feasible_mask, uncollected_mask, pair_feats = self._split(
            features
        )
        batch = features.shape[0]
        if self.n_poi == 0:
            ctx = features.new_zeros((batch, 2 * self.hidden_dim))
            return self.actor_finish_head(torch.cat([ctx, global_feats], dim=-1))

        g_exp = global_feats.unsqueeze(1).expand(-1, self.n_poi, -1)
        h = self.actor_cand_enc(torch.cat([cand_feats, g_exp], dim=-1))
        # Mask already-collected POIs out of attention keys when at least one uncollected POI exists.
        any_uncollected = uncollected_mask.any(dim=1, keepdim=True)
        pad_mask = torch.where(any_uncollected, ~uncollected_mask, torch.zeros_like(uncollected_mask))
        if self.use_pairwise_bias:
            assert pair_feats is not None
            pair_bias = self.actor_pair_bias(pair_feats.unsqueeze(-1)).permute(0, 3, 1, 2)
            pad_additive = torch.zeros(
                (batch, 1, 1, self.n_poi), dtype=h.dtype, device=h.device
            ).masked_fill(pad_mask[:, None, None, :], -1e9)
            attn_mask = (pair_bias + pad_additive).reshape(
                batch * self.num_heads, self.n_poi, self.n_poi
            )
            attn_out, _ = self.actor_attn(h, h, h, attn_mask=attn_mask, need_weights=False)
        else:
            attn_out, _ = self.actor_attn(h, h, h, key_padding_mask=pad_mask, need_weights=False)
        h = self.actor_norm1(h + attn_out)
        h = self.actor_norm2(h + self.actor_ffn(h))

        ctx = _masked_mean_max(h, feasible_mask)
        ctx_exp = ctx.unsqueeze(1).expand(-1, self.n_poi, -1)
        poi_logits = self.actor_poi_head(torch.cat([h, ctx_exp], dim=-1)).squeeze(-1)
        finish_logit = self.actor_finish_head(torch.cat([ctx, global_feats], dim=-1))
        return torch.cat([poi_logits, finish_logit], dim=-1)

    def forward_critic(self, features: torch.Tensor) -> torch.Tensor:
        cand_feats, global_feats, feasible_mask, _, _ = self._split(features)
        if self.n_poi == 0:
            pooled = features.new_zeros((features.shape[0], 2 * self.hidden_dim))
        else:
            g_exp = global_feats.unsqueeze(1).expand(-1, self.n_poi, -1)
            h_c = self.critic_cand_enc(torch.cat([cand_feats, g_exp], dim=-1))
            pooled = _masked_mean_max(h_c, feasible_mask)
        return self.critic_head(torch.cat([pooled, global_feats], dim=-1))

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.forward_actor(features), self.forward_critic(features)

    def init_output_heads(self, init_fn: Any) -> None:
        init_fn(self.actor_poi_head[-1], gain=0.01)
        init_fn(self.actor_finish_head[-1], gain=0.01)
        if self.use_pairwise_bias:
            init_fn(self.actor_pair_bias[-1], gain=0.01)


class WaypointAttentionPolicy(MaskableActorCriticPolicy):
    """Self-attention ``MaskableActorCriticPolicy`` equivariant across POI candidates."""

    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Space,
        lr_schedule: Schedule,
        *,
        hidden_dim: int = 128,
        num_heads: int = 4,
        cand_features: int = 11,
        global_features: int = 8,
        use_pairwise_bias: bool = False,
        **kwargs: Any,
    ) -> None:
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.cand_features = int(cand_features)
        self.global_features = int(global_features)
        self.use_pairwise_bias = bool(use_pairwise_bias)
        kwargs.setdefault("share_features_extractor", True)
        super().__init__(observation_space, action_space, lr_schedule, **kwargs)

    def _get_constructor_parameters(self) -> dict[str, Any]:
        data = super()._get_constructor_parameters()
        data.update(
            hidden_dim=self.hidden_dim,
            num_heads=self.num_heads,
            cand_features=self.cand_features,
            global_features=self.global_features,
            use_pairwise_bias=self.use_pairwise_bias,
        )
        return data

    def _build_mlp_extractor(self) -> None:
        assert isinstance(self.action_space, spaces.Discrete)
        self.mlp_extractor = _WaypointAttentionExtractor(
            n_poi=int(self.action_space.n) - 1,
            cand_features=self.cand_features,
            global_features=self.global_features,
            hidden_dim=self.hidden_dim,
            num_heads=self.num_heads,
            use_pairwise_bias=self.use_pairwise_bias,
        )

    def _build(self, lr_schedule: Schedule) -> None:
        self._build_mlp_extractor()
        self.action_net = nn.Identity()
        self.value_net = nn.Linear(self.mlp_extractor.latent_dim_vf, 1)
        if self.ortho_init:
            self.mlp_extractor.apply(partial(self.init_weights, gain=np.sqrt(2)))
            self.mlp_extractor.init_output_heads(self.init_weights)
            self.value_net.apply(partial(self.init_weights, gain=1.0))
        self.optimizer = self.optimizer_class(
            self.parameters(),
            lr=lr_schedule(1),
            **self.optimizer_kwargs,
        )

    def actor_parameters(self) -> list[nn.Parameter]:
        """Return parameters belonging strictly to the actor tower."""
        params = [
            *self.mlp_extractor.actor_cand_enc.parameters(),
            *self.mlp_extractor.actor_attn.parameters(),
            *self.mlp_extractor.actor_norm1.parameters(),
            *self.mlp_extractor.actor_ffn.parameters(),
            *self.mlp_extractor.actor_norm2.parameters(),
            *self.mlp_extractor.actor_poi_head.parameters(),
            *self.mlp_extractor.actor_finish_head.parameters(),
        ]
        if self.use_pairwise_bias:
            params.extend(self.mlp_extractor.actor_pair_bias.parameters())
        return params

    def critic_parameters(self) -> list[nn.Parameter]:
        """Return parameters belonging strictly to the critic tower."""
        return [
            *self.mlp_extractor.critic_cand_enc.parameters(),
            *self.mlp_extractor.critic_head.parameters(),
            *self.value_net.parameters(),
        ]
