"""Historical protocol gates use trusted archived payloads and disposable copies only."""
from copy import deepcopy
from pathlib import Path
import json
import os
import runpy
import shutil
import tempfile
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]


class HistoricalEvaluationTest(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = runpy.run_path(str(ROOT / 'scripts/train-ppo.py'))
        cls.archive = ROOT / 'experiments/m6a3-evidence/m6a2'
        cls.resource_dir = Path(os.environ['HORIZON_RESOURCES'])
        cls.config = cls.m['read_json'](cls.archive / 'config.json')
        cls.catalog = cls.m['read_json'](ROOT / 'fixtures/historical-evaluation-protocols.json')
        # Geometry is from the trusted catalog; integration below exports it independently.
        cls.exporter = Path(os.environ.get('PARKOUR_EXPORTER', ROOT / 'target/debug/parkour-benchmark'))
        cls.courses = cls.m['load_courses'](cls.config, cls.exporter)

    def setUp(self):
        (ROOT / ".local").mkdir(exist_ok=True)
        temporary = tempfile.TemporaryDirectory(dir=ROOT / '.local')
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)
        self.run = self.work / 'run'
        shutil.copytree(self.archive, self.run)
        self.config = deepcopy(type(self).config)
        self.courses = dict(type(self).courses)
        self.args = SimpleNamespace(run=self.run, step=131072, output=self.work / 'evaluation.json',
                                    transfer_config=None, protocol_name=None, exporter=self.exporter)

    def write(self, path, value):
        self.m['write_json'](path, value)

    def reject(self):
        with patch.object(self.m['TimedPPO'], 'load') as loader:
            with self.assertRaises(ValueError):
                self.m['evaluate_run'](self.args, self.config, self.courses, self.resource_dir, None)
            loader.assert_not_called()
        self.assertFalse(self.args.output.exists())

    def rejects_incompatible_source(self):
        """Check the catalog binding independently of its executable-input map."""
        record = self.m['read_json'](self.run / 'metrics/000131072.json')
        binding = self.catalog['checkpoints'][record['checkpoint_sha256']]
        expected = deepcopy(self.catalog['protocols'][binding['protocol_sha256']])
        prior = self.m['read_json'](self.run / 'provenance.json')
        actual = self.m['evaluation_protocol'](self.config, self.courses, prior, legacy=True)
        approved, local = expected.pop('executable_inputs'), actual.pop('executable_inputs')
        self.assertEqual(actual, expected)
        if local == approved:
            return False
        self.assertEqual({path for path in approved.keys() | local.keys() if approved.get(path) != local.get(path)}, {
            'python/horizon_parkour/__init__.py', 'python/horizon_parkour/full_map.py',
            'python/horizon_parkour/experimental_rewards.py',
            'python/horizon_parkour/m9b.py', 'python/horizon_parkour/map_policy.py',
            'python/horizon_parkour/ppo.py', 'python/horizon_parkour/route_course.py',
            'python/horizon_parkour/six_jump.py',
            'src/authoring.rs', 'src/bin/parkour-export.rs', 'src/course.rs', 'src/environment.rs',
            'src/generator.rs', 'src/python.rs', 'src/python/observation.rs', 'src/replay.rs',
        })
        with patch.object(self.m['TimedPPO'], 'load') as loader:
            with self.assertRaisesRegex(ValueError, '^evaluation protocol mismatch:'):
                self.m['evaluate_run'](self.args, self.config, self.courses, self.resource_dir, None)
            loader.assert_not_called()
        self.assertFalse(self.args.output.exists())
        return True

    def test_original_trusted_protocol_loads_and_reproduces_metrics(self):
        if self.rejects_incompatible_source():
            return
        from horizon_parkour import Resources
        self.m['evaluate_run'](self.args, self.config, self.courses, self.resource_dir, Resources(self.resource_dir))
        result = self.m['read_json'](self.args.output)
        expected = self.m['read_json'](self.run / 'metrics/000131072.json')
        self.assertEqual(result['evaluation'], expected['evaluation'])
        self.assertEqual(result['evaluation_protocol']['kind'], 'original')
        self.assertEqual(result['evaluation_protocol']['protocol_sha256'],
                         result['evaluation_protocol']['source_protocol_sha256'])

    def test_changed_course_rejected_before_loading(self):
        key = self.config['training_ids'][0]
        course = json.loads(self.courses[key])
        course['blocks'][0]['position']['x'] += 1
        self.courses[key] = json.dumps(course)
        self.reject()

    def test_changed_course_selection_rejected_before_loading(self):
        self.config['training_ids'] = [self.config['validation_ids'][0]]
        self.reject()

    def test_changed_horizon_rejected_before_loading(self):
        self.config['episode']['max_ticks'] = 1
        self.reject()

    def test_same_shaped_action_schema_rejected_before_loading(self):
        # v2 absolute yaw and v4 relative yaw both have [3,3,2,2,7].
        from horizon_parkour import ACTION_SIZES_V2, ACTION_SIZES_V4
        self.assertEqual(ACTION_SIZES_V2, ACTION_SIZES_V4)
        for action_version in (2, 4):
            with self.subTest(action_version=action_version):
                self.config['action_version'] = action_version
                prior = self.m['read_json'](self.run / 'provenance.json')
                prior['action_version'] = action_version
                self.write(self.run / 'provenance.json', prior)
                self.reject()

    def test_changed_digest_even_with_edited_metrics_rejected_before_loading(self):
        path = self.run / 'checkpoints/000131072.zip'
        with path.open('ab') as stream:
            stream.write(b'disposable corruption')
        self.reject()
        metrics = self.m['read_json'](self.run / 'metrics/000131072.json')
        metrics['checkpoint_sha256'] = self.m['digest'](path)
        self.write(self.run / 'metrics/000131072.json', metrics)
        self.reject()

    def test_task_and_eval_seed_rejected_before_loading(self):
        for key, value in [('task', 'forward_takeoff_v1'), ('eval_seed', 7)]:
            self.config = {**type(self).config, key: value}
            self.reject()

    def test_new_protocol_checks_equal_shaped_semantics_and_digest(self):
        # Synthetic protocol sidecar, still using the real trusted checkpoint.
        # This isolates v2/v4 from the legacy catalog's provenance gate.
        self.config['action_version'] = 2
        prior = self.m['read_json'](self.run / 'provenance.json')
        prior['action_version'] = 2
        self.write(self.run / 'provenance.json', prior)
        metrics_path = self.run / 'metrics/000131072.json'
        metrics = self.m['read_json'](metrics_path)
        metrics['evaluation_protocol'] = {
            'step': self.args.step, 'checkpoint_sha256': metrics['checkpoint_sha256'],
            'protocol': self.m['evaluation_protocol'](self.config, self.courses, prior)}
        self.write(metrics_path, metrics)
        read = self.m['read_json']
        def without_catalog(path):
            return {'checkpoints': {}, 'protocols': {}} if path.name == 'historical-evaluation-protocols.json' else read(path)
        with patch.dict(self.m['validate_evaluation'].__globals__, read_json=without_catalog):
            self.m['validate_evaluation'](self.run, self.args.step, self.config, self.courses, self.resource_dir)
            self.config['action_version'] = 4
            prior['action_version'] = 4
            self.write(self.run / 'provenance.json', prior)
            self.reject()

    def test_explicit_transfer_is_distinct_and_preserves_source_identity(self):
        transfer = deepcopy(self.config)
        transfer['episode']['max_ticks'] = 1
        self.args.transfer_config = self.work / 'transfer.json'
        self.write(self.args.transfer_config, transfer)
        self.reject()  # An unlabeled transfer is forbidden.
        self.args.protocol_name = 'one-tick-transfer'
        if self.rejects_incompatible_source():
            return
        from horizon_parkour import Resources
        self.m['evaluate_run'](self.args, self.config, self.courses, self.resource_dir, Resources(self.resource_dir))
        identity = self.m['read_json'](self.args.output)['evaluation_protocol']
        self.assertEqual(identity['kind'], 'transfer')
        self.assertEqual(identity['name'], 'one-tick-transfer')
        self.assertNotEqual(identity['protocol_sha256'], identity['source_protocol_sha256'])
        self.assertEqual(identity['protocol']['config']['episode']['max_ticks'], 1)

    def test_new_record_binds_runtime_and_checkpoint_before_loading(self):
        model = self.m['TimedPPO'].load(self.run / 'checkpoints/000131072.zip', device='cpu')
        # Re-save the trusted model into scratch through the production recorder;
        # no training or optimizer updates, and no archived bytes are changed.
        with patch.dict(self.m['record'].__globals__, assess=lambda *args: {}):
            self.m['record'](self.run, model, {}, self.config, None, self.courses)
        self.m['validate_evaluation'](self.run, self.args.step, self.config, self.courses, self.resource_dir)
        record_path = self.run / 'metrics/000131072.json'
        record = self.m['read_json'](record_path)
        record['evaluation_protocol']['protocol']['native_sha256'] = '0' * 64
        self.write(record_path, record)
        self.reject()
