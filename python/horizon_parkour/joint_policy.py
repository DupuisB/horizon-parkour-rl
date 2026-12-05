"""Behavior cloning over observed joint Action v7 packets."""

from math import isfinite

import torch
from torch import nn


class PolicyResidual(nn.Module):
    """An identity-initialized residual block in the actor's hidden space."""

    def __init__(self, width):
        super().__init__()
        self.expand = nn.Linear(width, width)
        self.project = nn.Linear(width, width)
        nn.init.zeros_(self.project.weight)
        nn.init.zeros_(self.project.bias)

    def forward(self, hidden):
        return hidden + self.project(torch.tanh(self.expand(hidden)))


class ObstacleBranch(nn.Module):
    """Share an embedding across forward depths and project its ordered outputs."""

    def __init__(self, observation_width, hidden_width):
        super().__init__()
        self.start, self.channels = {197: (103, 8), 269: (197, 12)}[observation_width]
        self.stop = self.start + 6 * self.channels
        self.depth = nn.Linear(self.channels, 16)
        self.project = nn.Linear(6 * 16, hidden_width, bias=False)
        nn.init.zeros_(self.project.weight)

    def forward(self, states):
        profiles = states[..., self.start:self.stop].unflatten(-1, (6, self.channels))
        return self.project(torch.tanh(self.depth(profiles)).flatten(-2))


class ObstacleInput(nn.Linear):
    def __init__(self, width, hidden_width, branches):
        super().__init__(width, hidden_width)
        self.branches = nn.ModuleList(ObstacleBranch(width, hidden_width) for _ in range(branches))

    def forward(self, states):
        features = super().forward(states)
        for branch in self.branches:
            features = features + branch(states)
        return features


class JointPolicy(nn.Module):
    def __init__(self, observation_width, actions, hidden_width=192, temperature=1., residual_blocks=0,
                 obstacle_branches=0):
        super().__init__()
        if not isfinite(temperature) or temperature <= 0:
            raise ValueError("sampling temperature must be positive and finite")
        if type(residual_blocks) is not int or residual_blocks < 0:
            raise ValueError("residual block count must be a nonnegative integer")
        if type(obstacle_branches) is not int or obstacle_branches < 0:
            raise ValueError("obstacle branch count must be a nonnegative integer")
        if obstacle_branches and observation_width not in (197, 269):
            raise ValueError("the obstacle encoder requires a runway or flank observation")
        self.observation_width = observation_width
        self.hidden_width = hidden_width
        self.temperature = temperature
        self.residual_blocks = residual_blocks
        self.obstacle_branches = obstacle_branches
        self.register_buffer("actions", actions)
        input_layer = (ObstacleInput(observation_width, hidden_width, obstacle_branches) if obstacle_branches
                       else nn.Linear(observation_width, hidden_width))
        self.network = nn.Sequential(
            input_layer, nn.Tanh(), nn.Linear(hidden_width, hidden_width), nn.Tanh(),
            *(PolicyResidual(hidden_width) for _ in range(residual_blocks)),
            nn.Linear(hidden_width, len(actions)),
        )

    def forward(self, states):
        return self.network(states)

    @torch.inference_mode()
    def predict(self, observations, deterministic=False):
        self.eval()
        logits = self(torch.as_tensor(observations, dtype=torch.float32))
        labels = (logits.argmax(dim=-1) if deterministic
                  else torch.distributions.Categorical(logits=logits / self.temperature).sample())
        return self.actions[labels].cpu().numpy(), None

    def save(self, path):
        checkpoint = {"observation_width": self.observation_width, "hidden_width": self.hidden_width,
                      "temperature": self.temperature, "state": self.state_dict()}
        if self.residual_blocks:
            checkpoint["residual_blocks"] = self.residual_blocks
        if self.obstacle_branches:
            checkpoint["obstacle_branches"] = self.obstacle_branches
        torch.save(checkpoint, path)

    @classmethod
    def load(cls, path):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        model = cls(saved["observation_width"], saved["state"]["actions"], saved["hidden_width"],
                    saved.get("temperature", 1.), saved.get("residual_blocks", 0), saved.get("obstacle_branches", 0))
        model.load_state_dict(saved["state"])
        return model
