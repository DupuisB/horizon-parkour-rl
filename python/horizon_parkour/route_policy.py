"""Course-relative observations for a shared ordered-landing policy."""

import json

import gymnasium as gym
import numpy as np

from . import STATE_WIDTH, _native
from .full_map import cell
from .staged import StagedBatch, ego_landing_features


LAYOUTS = ("staged", "ego", "lookahead", "support", "flight", "clearance", "clearance_3d", "transition", "terrain")
SUPPORT_LAYOUTS = ("support", "flight", "clearance", "clearance_3d", "transition")
FLIGHT_LAYOUTS = ("flight", "clearance", "clearance_3d", "transition")
CLEARANCE_LAYOUTS = ("clearance", "clearance_3d", "transition")
MOTION = (0, 1, 2, 3, 4, 7, 8, 9, 10, 11, 12, 13, 14)
NEAREST = 8


def support_boxes(blocks):
    """Group edge-connected, coplanar blocks into top-face bounds."""
    remaining = set(blocks)
    lows, highs = [], []
    while remaining:
        start = min(remaining)
        remaining.remove(start)
        part = [start]
        for x, y, z in part:
            for neighbor in ((x - 1, y, z), (x + 1, y, z), (x, y, z - 1), (x, y, z + 1)):
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    part.append(neighbor)
        coordinates = np.asarray(part)
        lows.append(coordinates.min(axis=0) + [0, 1, 0])
        highs.append(coordinates.max(axis=0) + [1, 1, 1])
    return np.asarray(lows), np.asarray(highs)


class RoutePolicyBatch(StagedBatch):
    """Expose ordered route and local support geometry without course IDs."""

    def __init__(self, definition, slots, *, layout, **kwargs):
        if layout not in LAYOUTS:
            raise ValueError(f"unknown observation layout {layout}")
        self.layout = layout
        blocks = [cell(block["position"]) for block in json.loads(definition)["blocks"]]
        self.block_centers = np.asarray(blocks) + [0.5, 1., 0.5]
        if layout in SUPPORT_LAYOUTS:
            self.support_min, self.support_max = support_boxes(blocks)
        if layout == "clearance_3d":
            self.clearance_geometry = _native.ClearanceGeometry(blocks)
        super().__init__(definition, slots, **kwargs)
        if layout != "staged":
            width = len(MOTION) + 11
            if layout in ("lookahead", "terrain"):
                width += 12
            if layout in SUPPORT_LAYOUTS:
                width += 6
            if layout in FLIGHT_LAYOUTS:
                width += 6
            if layout in CLEARANCE_LAYOUTS:
                width += 8
            if layout == "clearance_3d":
                width += _native.CLEARANCE_3D_WIDTH
            if layout == "transition":
                width += 12
            if layout == "terrain":
                width += NEAREST * 4
            self.single_observation_space = gym.spaces.Box(-1, 1, (width,), np.float32)
            self.observation_space = gym.vector.utils.batch_space(self.single_observation_space, slots)

    def _observe(self, obs, info):
        staged = super()._observe(obs, info)
        if self.layout == "staged":
            return staged
        motion = staged[:, MOTION]
        target = staged[:, STATE_WIDTH:]
        if self.layout == "ego":
            return np.column_stack((motion, target))
        yaw = info["yaw"]
        feet = info["position"]
        if self.layout in SUPPORT_LAYOUTS:
            supported = staged[:, 9] == 1.
            support = self._support(feet, yaw, supported)
            features = (motion, target, support)
            if self.layout in FLIGHT_LAYOUTS:
                features += (self._flight(info, staged[:, 3] == 1.),)
            if self.layout in CLEARANCE_LAYOUTS:
                floor = self._clearance(feet, yaw) & supported[:, None]
                features += (floor.astype(np.float32),)
            if self.layout == "clearance_3d":
                target_centers = self.target_centers[self._target_indices()]
                occupancy = self.clearance_geometry.encode(
                    feet.astype("<f8", copy=False).tobytes(),
                    yaw.astype("<f4", copy=False).tobytes(),
                    target_centers.astype("<f8", copy=False).tobytes(),
                )
                features += (np.frombuffer(occupancy, np.uint8).reshape(len(feet), -1),)
            if self.layout == "transition":
                features += (self._transition(yaw),)
            return np.column_stack(features)
        next_index = np.minimum(self.passed + 1, self.stage_count - 1)
        upcoming = ego_landing_features(feet, yaw, self.lows[next_index], self.highs[next_index])
        upcoming[:, 6:] = np.clip(upcoming[:, 6:] / 16, -1, 1)
        features = (motion, target, upcoming, self.passed >= self.platform_count)
        if self.layout == "terrain":
            features += (self._terrain(feet, yaw),)
        return np.column_stack(features).astype(np.float32)

    def _support(self, feet, yaw, supported):
        low, high = self.support_min, self.support_max
        distance = feet[:, None, :] - np.clip(feet[:, None, :], low, high)
        ids = np.argmin(np.sum(distance**2, axis=-1), axis=1)
        bounds = ego_landing_features(feet, yaw, low[ids], high[ids])
        features = np.column_stack((bounds[:, (0, 2)], np.clip(bounds[:, (6, 7, 9, 10)] / 4, -1, 1)))
        return np.where(supported[:, None], features, 0.).astype(np.float32)

    def _flight(self, info, grounded):
        feet = info["position"]
        velocity = info["velocity"]
        yaw = np.deg2rad(info["yaw"])
        target = self.target_centers[self._target_indices()]
        # A feature projection helps expose momentum. Native physics still runs every step.
        vertical = np.where(grounded, .42, velocity[:, 1])
        discriminant = vertical**2 + .16 * (feet[:, 1] - target[:, 1])
        duration = np.clip((vertical + np.sqrt(np.maximum(discriminant, 0.))) / .08, 0, 24)
        delta = target - feet
        projected = delta - duration[:, None] * velocity
        s, c = np.sin(yaw), np.cos(yaw)
        forward = -delta[:, 0] * s + delta[:, 2] * c
        lateral = delta[:, 0] * c + delta[:, 2] * s
        radius = np.maximum(np.hypot(forward, lateral), .001)
        return np.clip(np.column_stack((
            projected[:, 0] * c / 6 + projected[:, 2] * s / 6,
            -projected[:, 0] * s / 6 + projected[:, 2] * c / 6,
            duration / 24, discriminant >= 0., forward / radius, lateral / radius,
        )), -1, 1).astype(np.float32)

    def _clearance(self, origins, yaw):
        """Sample coplanar floor around an origin in four egocentric directions."""
        angle = np.deg2rad(yaw)
        side = np.column_stack((np.cos(angle), np.sin(angle)))
        forward = np.column_stack((-np.sin(angle), np.cos(angle)))
        directions = np.stack((forward, side, -forward, -side), axis=1)
        offset = np.concatenate((.45 * directions, .90 * directions), axis=1)
        probes = origins[:, None, (0, 2)] + offset
        delta = probes[:, :, None, :] - self.block_centers[None, None, :, (0, 2)]
        inside = np.all((delta >= -.5) & (delta < .5), axis=-1)
        height_matches = np.abs(origins[:, None, 1] - self.block_centers[None, :, 1]) < .05
        return (inside & height_matches[:, None, :]).any(axis=-1)

    def _transition(self, yaw):
        """Describe the next launch direction and floor at the pending landing."""
        current = self._target_indices()
        following = np.minimum(current + 1, self.stage_count - 1)
        landing = self.target_centers[current]
        offset = self.target_centers[following] - landing
        x, y, z = offset.T
        angle = np.deg2rad(yaw)
        sin, cos = np.sin(angle), np.cos(angle)
        departure = np.clip(np.column_stack((x * cos + z * sin, y, -x * sin + z * cos)) / 6, -1, 1)
        # Sample the physical platform top, including goals that are taller than one block.
        floor_origin = landing.copy()
        floor_origin[:, 1] = self.lows[current, 1]
        return np.column_stack((departure, following != current, self._clearance(floor_origin, yaw))).astype(np.float32)

    def _terrain(self, feet, yaw):
        offset = self.block_centers[None, :, :] - feet[:, None, :]
        distance = np.sum(offset**2, axis=-1)
        distances = np.argsort(distance, axis=1, kind="stable")[:, :NEAREST]
        near = np.take_along_axis(offset, distances[:, :, None], axis=1)
        distance = np.take_along_axis(distance, distances, axis=1)
        s = np.sin(np.deg2rad(yaw))[:, None]
        c = np.cos(np.deg2rad(yaw))[:, None]
        x, y, z = np.moveaxis(near, -1, 0)
        present = distance < 36
        tokens = np.stack(((x * c + z * s) / 6, y / 6, (-x * s + z * c) / 6, present), axis=-1)
        terrain = np.zeros((len(feet), NEAREST, 4), dtype=np.float32)
        terrain[:, :tokens.shape[1]] = np.where(present[:, :, None], tokens, 0)
        return terrain.reshape(len(feet), -1)
