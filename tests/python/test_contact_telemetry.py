import json
import os
import unittest

import numpy as np

from horizon_parkour import ParkourBatch, Resources


def point(x, y, z):
    return {"x": x, "y": y, "z": z}


def course(name, extras):
    return json.dumps({"id": name, "format_version": 1,
                       "spawn": {"position": [.5, 64., .5], "yaw": 0., "pitch": 0.},
                       "blocks": [{"position": block, "id": "minecraft:stone"}
                                  for block in [*(point(0, 63, z) for z in range(5)), *extras]],
                       "goal": {"min": point(0, 63, 4), "max": point(0, 63, 4)}})


class ContactTelemetryTest(unittest.TestCase):
    def test_native_wall_contact_differs_from_floor_and_ceiling_contact(self):
        definitions = [course("wall-contact", [point(0, y, 2) for y in (64, 65, 66)]),
                       course("ceiling-contact", [point(0, 66, 0)])]
        resources = Resources(os.environ["HORIZON_RESOURCES"])
        batch = ParkourBatch(definitions, resources=resources, max_ticks=60, fall_below_y=60.,
                             track_position=True, track_movement=True)
        self.addCleanup(batch.close)
        batch.reset(seed=3)
        neutral = np.tile([0, 0, 0, 0, 0, 3], (2, 1))
        batch.step(neutral)
        batch.step(neutral)
        self.assertEqual(batch._native.horizontal_contacts(), [False, False])
        actions = np.array([[1, 0, 0, 1, 0, 3], [0, 0, 1, 0, 0, 3]])
        contacts = []
        for _ in range(18):
            batch.step(actions)
            actions[1, 2] = 0
            contacts.append(batch._native.horizontal_contacts())
        self.assertTrue(any(left for left, _ in contacts))
        self.assertFalse(any(right for _, right in contacts))
        batch.reset(seed=3, mask=np.array([True, False]))
        self.assertFalse(batch._native.horizontal_contacts()[0])


if __name__ == "__main__":
    unittest.main()
