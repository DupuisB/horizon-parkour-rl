import json
import os
from pathlib import Path
import unittest
import numpy as np
from horizon_parkour import ParkourBatch, Resources

class RelativeTurningTest(unittest.TestCase):
    def test_accumulation_wrap_mask_rejection_and_reset(self):
        course = json.loads(Path("fixtures/courses/flat-platform.json").read_text())
        course["spawn"]["yaw"] = 170
        batch = ParkourBatch([json.dumps(course)] * 2, resources=Resources(os.environ["HORIZON_RESOURCES"]),
                             action_version=4, track_movement=True, max_ticks=100)
        self.addCleanup(batch.close)
        self.assertEqual(batch.single_action_space.nvec.tolist(), [3, 3, 2, 2, 7])
        batch.reset(seed=42)
        actions = np.array([[0,0,0,0,6], [0,0,0,0,0]])
        for expected in (-175, -160):
            _,_,_,_,info = batch.step(actions, active=np.array([True,False]))
            self.assertEqual(info["yaw"].tolist(), [expected,170])
        bad=actions.copy();bad[1,4]=7
        with self.assertRaises(ValueError): batch.step(bad)
        _,info=batch.reset(mask=np.array([False,True]))
        self.assertEqual(info["yaw"].tolist(),[-160,170])
        batch.reset()
        _,_,_,_,info=batch.step(np.array([[0,0,0,0,3],[0,0,0,0,0]]))
        self.assertEqual(info["yaw"].tolist(),[170,155])

    def test_each_requested_angle(self):
        definition=Path("fixtures/courses/flat-platform.json").read_text()
        batch=ParkourBatch([definition],action_version=4,track_movement=True)
        self.addCleanup(batch.close)
        for index,delta in enumerate((-15,-6,-2,0,2,6,15)):
            _,info=batch.reset(); before=info["yaw"][0]
            _,_,_,_,info=batch.step([[0,0,0,0,index]])
            self.assertAlmostEqual(info["yaw"][0],(before+delta+180)%360-180)
