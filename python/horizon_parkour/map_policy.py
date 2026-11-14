"""Versioned SB3 PPO policies and full-map feature extractors."""

from stable_baselines3.common.policies import MultiInputActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
import torch
from torch import nn

from .full_map import FINISH_WIDTH, PLAYER_WIDTH, ROUTE_HINT_WIDTH


class FullMapExtractorV1(BaseFeaturesExtractor):
    """Extractor used by the pre-review smoke checkpoints."""

    QUERIES = 8
    WIDTH = 64
    FINISH_WIDTH = 6
    HINT_WIDTH = 4

    def __init__(self, observation_space):
        super().__init__(observation_space, features_dim=self.QUERIES * self.WIDTH + 2 * self.WIDTH)
        self.block_mlp = nn.Sequential(nn.Linear(4, 64), nn.ReLU(), nn.Linear(64, 64))
        self.query = nn.Linear(PLAYER_WIDTH + self.FINISH_WIDTH, self.QUERIES * self.WIDTH)
        self.attention = nn.MultiheadAttention(self.WIDTH, 4, batch_first=True)
        self.local = nn.Sequential(nn.Flatten(), nn.Linear(7 * 9 * 9, self.WIDTH), nn.ReLU())
        self.state = nn.Sequential(nn.Linear(PLAYER_WIDTH + self.FINISH_WIDTH + self.HINT_WIDTH, self.WIDTH),
                                   nn.ReLU())

    def context_features(self, obs):
        finish = obs["finish"].float() / 16
        hint = torch.cat((obs["route_hint"][:, :1], obs["route_hint"][:, 1:] / 16), dim=1)
        return finish, hint

    def forward(self, obs):
        finish, hint = self.context_features(obs)
        context = torch.cat((obs["player"], finish), dim=1)
        queries = self.query(context).reshape(-1, self.QUERIES, self.WIDTH)

        # Canonical padding is trailing. Trim only the common padded suffix.
        valid = obs["valid_blocks"].bool()
        token_count = max(1, int(valid.sum(dim=1).max()))
        valid = valid[:, :token_count]
        blocks = obs["blocks"][:, :token_count]
        # Subtract the integer cell before conversion, even near the world border.
        relative = (blocks[..., :3].long() - obs["player_cell"][:, None].long()).float() / 16
        tokens = torch.cat((relative, blocks[..., 3:].float() / 2), dim=-1)
        keys = self.block_mlp(tokens.masked_fill(~valid[..., None], 0))
        present = valid.any(dim=1, keepdim=True)
        padding = ~valid
        padding[:, 0] &= present[:, 0]  # Finite softmax for placeholder rows.
        pooled, _ = self.attention(queries, keys, keys, key_padding_mask=padding, need_weights=False)
        return torch.cat((pooled.flatten(1) * present, self.local(obs["local"].float()),
                          self.state(torch.cat((context, hint), dim=1))), dim=1)


class FullMapPolicyV1(MultiInputActorCriticPolicy):
    """Keep coordinate tensors integral through SB3 inference and optimization."""

    extractor_class = FullMapExtractorV1

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not self.share_features_extractor or type(self.features_extractor) is not self.extractor_class:
            raise ValueError("full-map PPO requires its matching shared feature extractor")

    def extract_features(self, obs, features_extractor=None):
        # SB3 Box preprocessing casts every key to float32. The extractor
        # preprocesses each key after deriving relative integer coordinates.
        return (features_extractor or self.features_extractor)(obs)

    def get_distribution(self, obs):
        latent = self.mlp_extractor.forward_actor(self.extract_features(obs))
        return self._get_action_dist_from_latent(latent)

    def predict_values(self, obs):
        latent = self.mlp_extractor.forward_critic(self.extract_features(obs))
        return self.value_net(latent)


class FullMapExtractorV2(FullMapExtractorV1):
    """Extractor for observation v6 with the reviewed goal and route channels."""

    FINISH_WIDTH = FINISH_WIDTH
    HINT_WIDTH = ROUTE_HINT_WIDTH

    def __init__(self, observation_space):
        if (observation_space["finish"].shape != (self.FINISH_WIDTH,)
                or observation_space["route_hint"].shape != (self.HINT_WIDTH,)):
            raise ValueError("full-map PPO v2 requires the reviewed observation v6 shapes")
        super().__init__(observation_space)

    def context_features(self, obs):
        finish, hint = obs["finish"].float(), obs["route_hint"].float()
        return (
            torch.cat((finish[:, :6], finish[:, 6:] / 16), dim=1),
            torch.cat((hint[:, :8], hint[:, 8:] / 16), dim=1),
        )


class FullMapPolicyV2(FullMapPolicyV1):
    extractor_class = FullMapExtractorV2
