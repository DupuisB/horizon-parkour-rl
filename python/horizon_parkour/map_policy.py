"""SB3 PPO policy and full-map feature extractor for observation v6."""

from stable_baselines3.common.policies import MultiInputActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
import torch
from torch import nn

from .full_map import FINISH_WIDTH, PLAYER_WIDTH, ROUTE_HINT_WIDTH


class FullMapExtractorV2(BaseFeaturesExtractor):
    """Attention extractor over canonical padded blocks plus player and local grids."""

    QUERIES = 8
    WIDTH = 64

    def __init__(self, observation_space):
        if (observation_space["finish"].shape != (FINISH_WIDTH,)
                or observation_space["route_hint"].shape != (ROUTE_HINT_WIDTH,)):
            raise ValueError("full-map PPO v2 requires the reviewed observation v6 shapes")
        super().__init__(observation_space, features_dim=self.QUERIES * self.WIDTH + 2 * self.WIDTH)
        self.block_mlp = nn.Sequential(nn.Linear(4, 64), nn.ReLU(), nn.Linear(64, 64))
        self.query = nn.Linear(PLAYER_WIDTH + FINISH_WIDTH, self.QUERIES * self.WIDTH)
        self.attention = nn.MultiheadAttention(self.WIDTH, 4, batch_first=True)
        self.local = nn.Sequential(nn.Flatten(), nn.Linear(7 * 9 * 9, self.WIDTH), nn.ReLU())
        self.state = nn.Sequential(nn.Linear(PLAYER_WIDTH + FINISH_WIDTH + ROUTE_HINT_WIDTH, self.WIDTH),
                                   nn.ReLU())

    def forward(self, obs):
        finish, hint = obs["finish"].float(), obs["route_hint"].float()
        finish = torch.cat((finish[:, :6], finish[:, 6:] / 16), dim=1)
        hint = torch.cat((hint[:, :8], hint[:, 8:] / 16), dim=1)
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


class FullMapPolicyV2(MultiInputActorCriticPolicy):
    """Keep coordinate tensors integral through SB3 inference and optimization."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not self.share_features_extractor or type(self.features_extractor) is not FullMapExtractorV2:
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
