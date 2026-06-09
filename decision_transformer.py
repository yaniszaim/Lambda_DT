from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class DecisionTransformerConfig:
    state_dim: int
    action_dim: int
    context_length: int
    hidden_size: int
    n_layer: int
    n_head: int
    dropout: float
    max_timestep: int


class DecisionTransformer(nn.Module):
    sequence_width = 3
    return_token_index = 0
    state_token_index = 1
    action_token_index = 2

    def __init__(self, config: DecisionTransformerConfig) -> None:
        super().__init__()
        self.config = config
        hidden = config.hidden_size

        self.state_embed = nn.Linear(config.state_dim, hidden)
        self.action_embed = nn.Linear(config.action_dim, hidden)
        self.return_embed = nn.Linear(1, hidden)
        self.time_embed = nn.Embedding(config.max_timestep, hidden)
        self.modality_embed = nn.Parameter(torch.zeros(self.sequence_width, hidden))
        self.embed_ln = nn.LayerNorm(hidden)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=config.n_head,
            dim_feedforward=4 * hidden,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=config.n_layer)
        self.action_head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, config.action_dim))

    def _time_embedding(self, timesteps: torch.Tensor) -> torch.Tensor:
        clipped = timesteps.clamp(max=self.config.max_timestep - 1)
        return self.time_embed(clipped)

    def _build_modal_tokens(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        returns_to_go: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> list[torch.Tensor]:
        time_embed = self._time_embedding(timesteps)
        return [
            self.return_embed(returns_to_go) + time_embed + self.modality_embed[0],
            self.state_embed(states) + time_embed + self.modality_embed[1],
            self.action_embed(actions) + time_embed + self.modality_embed[2],
        ]

    def forward(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        returns_to_go: torch.Tensor,
        timesteps: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, context_length, _ = states.shape
        modal_tokens = self._build_modal_tokens(states, actions, returns_to_go, timesteps)
        stacked = torch.stack(modal_tokens, dim=2)
        tokens = stacked.reshape(batch_size, context_length * self.sequence_width, self.config.hidden_size)
        tokens = self.embed_ln(tokens)

        expanded_mask = attention_mask.repeat_interleave(self.sequence_width, dim=1).bool()
        sequence_length = tokens.size(1)
        causal_mask = torch.triu(
            torch.ones(sequence_length, sequence_length, dtype=torch.bool, device=tokens.device),
            diagonal=1,
        )

        encoded = self.transformer(
            tokens,
            mask=causal_mask,
            src_key_padding_mask=~expanded_mask,
        )

        # In the canonical DT setup with [RTG_t, s_t, a_t], the state token is used to
        # predict the current action because it precedes a_t under the causal mask.
        encoded = encoded.reshape(batch_size, context_length, self.sequence_width, self.config.hidden_size)
        state_hidden = encoded[:, :, self.state_token_index, :]
        logits = self.action_head(state_hidden)
        return torch.softmax(logits, dim=-1)
