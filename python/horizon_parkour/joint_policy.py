"""Behavior cloning over observed joint Action v7 packets."""

from math import isfinite

import torch
from torch import nn


class JointPolicy(nn.Module):
    def __init__(self, observation_width, actions, hidden_width=192, temperature=1.):
        super().__init__()
        if not isfinite(temperature) or temperature <= 0:
            raise ValueError("sampling temperature must be positive and finite")
        self.observation_width = observation_width
        self.hidden_width = hidden_width
        self.temperature = temperature
        self.register_buffer("actions", actions)
        self.network = nn.Sequential(
            nn.Linear(observation_width, hidden_width), nn.Tanh(),
            nn.Linear(hidden_width, hidden_width), nn.Tanh(),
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
        torch.save({"observation_width": self.observation_width, "hidden_width": self.hidden_width,
                    "temperature": self.temperature, "state": self.state_dict()}, path)

    @classmethod
    def load(cls, path):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        model = cls(saved["observation_width"], saved["state"]["actions"], saved["hidden_width"],
                    saved.get("temperature", 1.))
        model.load_state_dict(saved["state"])
        return model
