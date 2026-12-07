"""Target-aligned occupancy and proprioception for ordered route policies."""

from math import prod

import numpy as np

from .. import _native


VOXEL_LAYOUT = "voxel"
VOXEL_SHAPE = getattr(_native, "VOXEL_SHAPE", (8, 17, 11))
PLAYER_COLUMNS = (0, 1, 2, 3, 4, 7, 8, 10, 11, 12, 13)
PROPRIO_WIDTH = len(PLAYER_COLUMNS) + 6
VOXEL_WIDTH = PROPRIO_WIDTH + prod(VOXEL_SHAPE)


def observe_voxels(geometry, player, feet, yaw, current, following, has_following):
    """Flatten proprioception followed by binary (height, depth, lateral) occupancy."""
    angle = np.deg2rad(yaw.astype(np.float64))
    s, c = np.sin(angle), np.cos(angle)

    def ego_offset(target):
        x, y, z = (target - feet).T
        return np.clip(np.column_stack((x * c + z * s, y, -x * s + z * c)) / 8, -1, 1)

    result = np.empty((len(feet), VOXEL_WIDTH), dtype=np.float32)
    result[:, :len(PLAYER_COLUMNS)] = player[:, PLAYER_COLUMNS]
    result[:, len(PLAYER_COLUMNS):len(PLAYER_COLUMNS) + 3] = ego_offset(current)
    result[:, len(PLAYER_COLUMNS) + 3:PROPRIO_WIDTH] = np.where(
        has_following[:, None], ego_offset(following), 0.,
    )
    cells = geometry.encode(feet.astype("<f8", copy=False).tobytes(), yaw.astype("<f4", copy=False).tobytes(),
                            current.astype("<f8", copy=False).tobytes())
    result[:, PROPRIO_WIDTH:] = np.frombuffer(cells, np.uint8).reshape(len(feet), prod(VOXEL_SHAPE))
    return result
