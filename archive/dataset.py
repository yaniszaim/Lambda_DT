from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset


def _safe_stats(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = values.mean(axis=0)
    std = values.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


def transform_lambda_values(values: np.ndarray) -> np.ndarray:
    return np.log10(np.clip(values, 1e-6, None))


@dataclass
class Normalizer:
    state_mean: np.ndarray
    state_std: np.ndarray
    rtg_mean: np.ndarray
    rtg_std: np.ndarray
    lambda_mean: np.ndarray
    lambda_std: np.ndarray

    def to_dict(self) -> dict[str, list[float]]:
        return {
            "state_mean": self.state_mean.tolist(),
            "state_std": self.state_std.tolist(),
            "rtg_mean": self.rtg_mean.tolist(),
            "rtg_std": self.rtg_std.tolist(),
            "lambda_mean": self.lambda_mean.tolist(),
            "lambda_std": self.lambda_std.tolist(),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "Normalizer":
        return cls(
            state_mean=np.asarray(payload["state_mean"], dtype=np.float32),
            state_std=np.asarray(payload["state_std"], dtype=np.float32),
            rtg_mean=np.asarray(payload["rtg_mean"], dtype=np.float32),
            rtg_std=np.asarray(payload["rtg_std"], dtype=np.float32),
            lambda_mean=np.asarray(payload["lambda_mean"], dtype=np.float32),
            lambda_std=np.asarray(payload["lambda_std"], dtype=np.float32),
        )


def fit_normalizer(trajectories: list[dict[str, Any]]) -> Normalizer:
    states = np.concatenate([trajectory["states"] for trajectory in trajectories], axis=0)
    rtg = np.concatenate([trajectory["returns_to_go"] for trajectory in trajectories], axis=0).reshape(-1, 1)
    lambdas = np.concatenate([trajectory["lambdas"] for trajectory in trajectories], axis=0).reshape(-1, 1)
    transformed_lambdas = transform_lambda_values(lambdas)

    state_mean, state_std = _safe_stats(states)
    rtg_mean, rtg_std = _safe_stats(rtg)
    lambda_mean, lambda_std = _safe_stats(transformed_lambdas)

    return Normalizer(
        state_mean=state_mean,
        state_std=state_std,
        rtg_mean=rtg_mean,
        rtg_std=rtg_std,
        lambda_mean=lambda_mean,
        lambda_std=lambda_std,
    )


def normalize_array(values: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (values - mean) / std


class TrajectoryDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(
        self,
        trajectories: list[dict[str, Any]],
        context_length: int,
        normalizer: Normalizer | None = None,
        sample_stride: int = 1,
    ) -> None:
        self.trajectories = trajectories
        self.context_length = context_length
        self.normalizer = normalizer or fit_normalizer(trajectories)
        self.sample_stride = max(1, sample_stride)
        self.strategy_names = sorted({str(trajectory["strategy_name"]) for trajectory in trajectories})
        self.strategy_name_to_index = {
            strategy_name: strategy_index
            for strategy_index, strategy_name in enumerate(self.strategy_names)
        }
        self.samples = []
        for trajectory_index, trajectory in enumerate(trajectories):
            endpoints = list(range(0, len(trajectory["states"]), self.sample_stride))
            if endpoints[-1] != len(trajectory["states"]) - 1:
                endpoints.append(len(trajectory["states"]) - 1)
            self.samples.extend((trajectory_index, end_step) for end_step in endpoints)
        self.state_dim = trajectories[0]["states"].shape[1]
        self.action_dim = trajectories[0]["actions"].shape[1]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        trajectory_index, end_step = self.samples[index]
        trajectory = self.trajectories[trajectory_index]
        start_step = max(0, end_step - self.context_length + 1)
        seq_len = end_step - start_step + 1

        states = trajectory["states"][start_step : end_step + 1]
        actions = trajectory["actions"][start_step : end_step + 1]
        returns_to_go = trajectory["returns_to_go"][start_step : end_step + 1].reshape(-1, 1)
        lambdas = trajectory["lambdas"][start_step : end_step + 1].reshape(-1, 1)
        timesteps = np.arange(start_step, end_step + 1, dtype=np.int64)

        prev_actions = np.zeros_like(actions)
        if start_step == 0:
            prev_actions[1:] = actions[:-1]
        else:
            previous_slice = trajectory["actions"][start_step - 1 : end_step]
            prev_actions[:] = previous_slice

        states = normalize_array(states, self.normalizer.state_mean, self.normalizer.state_std)
        returns_to_go = normalize_array(returns_to_go, self.normalizer.rtg_mean, self.normalizer.rtg_std)
        lambdas = transform_lambda_values(lambdas)
        lambdas = normalize_array(lambdas, self.normalizer.lambda_mean, self.normalizer.lambda_std)

        pad = self.context_length - seq_len
        state_pad = np.zeros((pad, self.state_dim), dtype=np.float32)
        action_pad = np.zeros((pad, self.action_dim), dtype=np.float32)
        scalar_pad = np.zeros((pad, 1), dtype=np.float32)
        timestep_pad = np.zeros(pad, dtype=np.int64)
        mask_pad = np.zeros(pad, dtype=np.float32)

        batch = {
            "states": np.vstack([state_pad, states.astype(np.float32)]),
            "actions": np.vstack([action_pad, actions.astype(np.float32)]),
            "prev_actions": np.vstack([action_pad, prev_actions.astype(np.float32)]),
            "returns_to_go": np.vstack([scalar_pad, returns_to_go.astype(np.float32)]),
            "lambdas": np.vstack([scalar_pad, lambdas.astype(np.float32)]),
            "timesteps": np.concatenate([timestep_pad, timesteps]),
            "attention_mask": np.concatenate([mask_pad, np.ones(seq_len, dtype=np.float32)]),
            "trajectory_index": np.asarray(trajectory_index, dtype=np.int64),
            "strategy_index": np.asarray(
                self.strategy_name_to_index[str(trajectory["strategy_name"])],
                dtype=np.int64,
            ),
            "end_step": np.asarray(end_step, dtype=np.int64),
        }

        return {key: torch.tensor(value) for key, value in batch.items()}
