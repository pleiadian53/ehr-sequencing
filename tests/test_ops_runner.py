"""
ops.gpu_runner.launch: job status decides fetch/teardown, never the log stream.

SkyPilot and rsync are faked; no cloud calls are made.
"""

import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ops import gpu_runner  # noqa: E402
from ops.gpu_runner import InfraConfig  # noqa: E402


class FakeSky:
    """Scripted return codes for `sky launch`, `sky logs`, `sky logs --status`, rsync."""

    def __init__(self, launch=0, stream=(), status=(), rsync=0):
        self.launch, self.rsync = launch, rsync
        self.stream, self.status = list(stream), list(status)
        self.calls = []

    def run(self, cmd, check=False, **_):
        self.calls.append(cmd)
        if cmd[0] == 'rsync':
            rc = self.rsync
        elif cmd[1] == 'launch':
            rc = self.launch
        elif cmd[1:3] == ['logs', '--status']:
            rc = self.status.pop(0)
        elif cmd[1] == 'logs':
            rc = self.stream.pop(0) if self.stream else 0
        else:                                   # sky down
            rc = 0
        if check and rc:
            raise subprocess.CalledProcessError(rc, cmd)
        return subprocess.CompletedProcess(cmd, rc)

    def ran(self, *prefix):
        return any(c[:len(prefix)] == list(prefix) for c in self.calls)


@pytest.fixture
def run_launch(monkeypatch, tmp_path):
    def _run(fake, cluster_up=True):
        monkeypatch.setattr(gpu_runner.subprocess, 'run', fake.run)
        monkeypatch.setattr(gpu_runner.time, 'sleep', lambda s: None)
        monkeypatch.setattr(gpu_runner, 'sky_bin', lambda: 'sky')
        monkeypatch.setattr(gpu_runner, 'write_generated', lambda cfg: tmp_path / 'job.yaml')
        monkeypatch.setattr(gpu_runner, 'cluster_is_up', lambda name: cluster_up)
        gpu_runner.launch({'name': 'job'}, InfraConfig.from_yaml(), output_local=tmp_path)
    return _run


def test_dropped_log_stream_reattaches_then_fetches_and_tears_down(run_launch):
    # The stream drops (rc=1) while the job is still running (101), then it succeeds.
    fake = FakeSky(stream=[1, 0], status=[gpu_runner.JOB_NOT_FINISHED, gpu_runner.JOB_SUCCEEDED])
    run_launch(fake)
    assert fake.calls[0][-1] == '--detach-run'
    assert sum(c[1:] == ['logs', 'job'] for c in fake.calls if c[0] == 'sky') == 2
    assert fake.ran('rsync') and fake.ran('sky', 'down', 'job')


def test_failed_job_still_fetches_partial_results(run_launch):
    fake = FakeSky(status=[gpu_runner.JOB_FAILED])
    with pytest.raises(RuntimeError, match='status code 100'):
        run_launch(fake)
    assert fake.ran('rsync') and fake.ran('sky', 'down', 'job')


def test_unknown_status_keeps_pod(run_launch):
    fake = FakeSky(status=[1] * 5)
    with pytest.raises(RuntimeError, match='kept alive'):
        run_launch(fake)
    assert not fake.ran('rsync') and not fake.ran('sky', 'down')


def test_fetch_failure_keeps_pod(run_launch):
    fake = FakeSky(status=[gpu_runner.JOB_SUCCEEDED], rsync=23)
    with pytest.raises(RuntimeError, match='fetch failed'):
        run_launch(fake)
    assert not fake.ran('sky', 'down')


def test_provisioning_failure_without_cluster_skips_teardown(run_launch):
    fake = FakeSky(launch=1)
    with pytest.raises(RuntimeError, match='provisioning or setup failed'):
        run_launch(fake, cluster_up=False)
    assert not fake.ran('sky', 'down') and not fake.ran('rsync')
