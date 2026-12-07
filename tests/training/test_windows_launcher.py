import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest


@unittest.skipUnless(os.name == "nt", "Windows launcher")
class WindowsLauncherTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(prefix="parkour launcher ")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.project = self.root / "test project"
        scripts = self.project / "scripts"
        scripts.mkdir(parents=True)
        launcher = Path(__file__).resolve().parents[2] / "scripts/launch-minecraft.ps1"
        shutil.copyfile(launcher, scripts / launcher.name)
        # Stub only the boundary that starts the executable. Every launcher
        # preflight and argument calculation runs with real scratch paths.
        (scripts / "windows-common.ps1").write_text(r"""
$ErrorActionPreference = 'Stop'
$script:Project = Split-Path $PSScriptRoot -Parent
$env:HORIZON_RESOURCES = Join-Path (Split-Path $Project -Parent) 'resources\26.3'
function Run([string]$Program, [string[]]$Arguments) {
    Write-Output "Stub resources: $env:HORIZON_RESOURCES"
    Write-Output "Stub archive: $env:PARKOUR_EXPERIMENT_DIR"
    Write-Output "Stub arguments: $($Arguments -join '|')"
}
""")
        self.shell = shutil.which("pwsh") or shutil.which("powershell")

    def touch(self, name):
        path = self.project / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        return path

    def launch(self, args=""):
        path = str(self.project / "scripts/launch-minecraft.ps1").replace("'", "''")
        call = f"& '{path}' {args}"
        return subprocess.run([self.shell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", call],
                              cwd=self.root, capture_output=True, text=True, timeout=12)

    def test_missing_bundle_includes_provisioning_before_build_errors(self):
        result = self.launch()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Copy the full prepared bundle", result.stderr)
        self.assertNotIn("Stub arguments", result.stdout)

    def test_studio_title_and_explicit_archive_root(self):
        for file in (".local/windows/target/fast/horizon-client.exe", ".venv/Scripts/python.exe",
                     "target/debug/parkour-export.exe", "bundle/horizon-resources.json"):
            self.touch(file)
        result = self.launch("-Title -ArchiveRoot 'old runs' -ClientArguments @('--resources','bundle')")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("--world|", result.stdout)
        self.assertIn(f"Stub archive: {self.project / 'old runs'}", result.stdout)

    def test_alternate_cwd_relative_resource_and_effective_log_overrides(self):
        for file in (".local/windows/target/fast/horizon-client.exe", ".venv/Scripts/python.exe",
                     "target/debug/parkour-export.exe", "bundle copy/horizon-resources.json"):
            self.touch(file)
        result = self.launch("-World 'World A' -ClientArguments @('--resources','bundle copy',"
                             "'--game-dir','game copy','--home','log home','--player-dir','player logs')")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f"Log: {self.project / 'player logs/logs/latest.log'}", result.stdout)
        self.assertIn(f"Stub resources: {self.project / 'bundle copy'}", result.stdout)
        self.assertIn("--world|World A", result.stdout)
        self.assertEqual(result.stdout.count("--home|"), 1)
        self.assertIn("--home|log home", result.stdout)
        result = self.launch("-ClientArguments @('--resources','bundle copy','--game-dir','game copy')")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f"Log: {self.project / 'game copy/logs/latest.log'}", result.stdout)
        self.assertIn(f"--home|{self.project / 'game copy'}", result.stdout)
