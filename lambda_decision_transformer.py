from __future__ import annotations

import torch
from torch import nn

from decision_transformer import DecisionTransformer, DecisionTransformerConfig


class LambdaDecisionTransformer(DecisionTransformer):
    sequence_width = 4
    action_token_index = 3

    def __init__(self, config: DecisionTransformerConfig) -> None:
        super().__init__(config)
        hidden = config.hidden_size
        self.lambda_embed = nn.Linear(1, hidden)
        self.modality_embed = nn.Parameter(torch.zeros(self.sequence_width, hidden))
        self.embed_ln = nn.LayerNorm(hidden)
        self.action_head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, config.action_dim))

    def _build_modal_tokens(
        self,
        states: torch.Tensor,
        prev_actions: torch.Tensor,
        returns_to_go: torch.Tensor,
        timesteps: torch.Tensor,
        lambdas: torch.Tensor | None = None,
    ) -> list[torch.Tensor]:
        if lambdas is None:
            raise ValueError("LambdaDecisionTransformer requires lambda inputs.")
        time_embed = self._time_embedding(timesteps)
        return [
            self.lambda_embed(lambdas) + time_embed + self.modality_embed[0],
            self.return_embed(returns_to_go) + time_embed + self.modality_embed[1],
            self.state_embed(states) + time_embed + self.modality_embed[2],
            self.action_embed(prev_actions) + time_embed + self.modality_embed[3],
        ]

    def forward(
        self,
        states: torch.Tensor,
        prev_actions: torch.Tensor,
        returns_to_go: torch.Tensor,
        timesteps: torch.Tensor,
        attention_mask: torch.Tensor,
        lambdas: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, context_length, _ = states.shape
        modal_tokens = self._build_modal_tokens(
            states=states,
            prev_actions=prev_actions,
            returns_to_go=returns_to_go,
            timesteps=timesteps,
            lambdas=lambdas,
        )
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
        action_hidden = encoded[:, self.action_token_index :: self.sequence_width, :]
        logits = self.action_head(action_hidden)
        return torch.softmax(logits, dim=-1)


class ReturnConcatLambdaDecisionTransformer(DecisionTransformer):
    sequence_width = 3
    action_token_index = 2

    def __init__(self, config: DecisionTransformerConfig) -> None:
        super().__init__(config)
        hidden = config.hidden_size
        self.return_lambda_embed = nn.Linear(2, hidden)
        self.modality_embed = nn.Parameter(torch.zeros(self.sequence_width, hidden))
        self.embed_ln = nn.LayerNorm(hidden)
        self.action_head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, config.action_dim))

    def _build_modal_tokens(
        self,
        states: torch.Tensor,
        prev_actions: torch.Tensor,
        returns_to_go: torch.Tensor,
        timesteps: torch.Tensor,
        lambdas: torch.Tensor | None = None,
    ) -> list[torch.Tensor]:
        if lambdas is None:
            raise ValueError("ReturnConcatLambdaDecisionTransformer requires lambda inputs.")
        time_embed = self._time_embedding(timesteps)
        return_lambda = torch.cat([returns_to_go, lambdas], dim=-1)
        return [
            self.return_lambda_embed(return_lambda) + time_embed + self.modality_embed[0],
            self.state_embed(states) + time_embed + self.modality_embed[1],
            self.action_embed(prev_actions) + time_embed + self.modality_embed[2],
        ]

    def forward(
        self,
        states: torch.Tensor,
        prev_actions: torch.Tensor,
        returns_to_go: torch.Tensor,
        timesteps: torch.Tensor,
        attention_mask: torch.Tensor,
        lambdas: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, context_length, _ = states.shape
        modal_tokens = self._build_modal_tokens(
            states=states,
            prev_actions=prev_actions,
            returns_to_go=returns_to_go,
            timesteps=timesteps,
            lambdas=lambdas,
        )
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
        action_hidden = encoded[:, self.action_token_index :: self.sequence_width, :]
        logits = self.action_head(action_hidden)
        return torch.softmax(logits, dim=-1)
