"""Retain successful policy-generated prefixes for staged PPO rehearsal."""

from collections import defaultdict, deque

import numpy as np
import torch


class PolicyPrefixMemory:
    def __init__(self, capacity=16):
        self.episodes = defaultdict(lambda: deque(maxlen=capacity))

    def collect(self, model, batch, depth, count, seed):
        """Collect training-only successes from the original spawn."""
        batch.set_depth(depth)
        start_ticks = batch.native_ticks
        accepted = 0
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            for start in range(0, count, batch.num_envs):
                active = np.arange(batch.num_envs) < min(batch.num_envs, count - start)
                obs, _ = batch.reset(seed=seed + start, mask=active)
                states = [[] for _ in range(batch.num_envs)]
                actions = [[] for _ in range(batch.num_envs)]
                while active.any():
                    command = np.tile(batch.neutral_action, (batch.num_envs, 1))
                    command[active], _ = model.predict(obs[active], deterministic=False)
                    for slot in np.flatnonzero(active):
                        states[slot].append(obs[slot].copy())
                        actions[slot].append(command[slot].copy())
                    obs, _, ended, truncated, info = batch.step(command, active=active)
                    done = active & (ended | truncated)
                    for slot in np.flatnonzero(done & (info["passed"] >= depth)):
                        self.episodes[depth].append((
                            torch.from_numpy(np.asarray(states[slot])),
                            torch.from_numpy(np.asarray(actions[slot])),
                        ))
                        accepted += 1
                    active &= ~done
        return {"depth": depth, "seed": seed, "sampled": count, "accepted": accepted,
                "ticks": batch.native_ticks - start_ticks}

    def batch(self, rng, count=256):
        stages = [depth for depth, episodes in self.episodes.items() if episodes]
        if not stages:
            return None
        # Preserve earlier skills while preferentially revisiting the newest successful stage.
        depth = max(stages) if rng.random() < .6 else int(rng.choice(stages))
        episodes = self.episodes[depth]
        obs, actions = episodes[rng.integers(len(episodes))]
        ids = rng.integers(len(obs), size=min(count, len(obs)))
        return obs[ids], actions[ids]
