"""Fresh-process contracts for independently owned registration modules."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def test_optimizer_and_landscape_registries_discover_domain_files(tmp_path) -> None:
    source_root = Path(__file__).parents[2] / "src"
    copied_source = tmp_path / "src"
    shutil.copytree(source_root, copied_source)
    package = copied_source / "optimizer_arena"
    (package / "optimizers" / "fixture.py").write_text(
        '''from optimizer_arena.optimizers import register_optimizer

class FixtureOptimizer:
    name = "fixture-optimizer"
    def initialize(self, params): return {}
    def step(self, params, state, gradient_fn, context, action=None): return None

register_optimizer(FixtureOptimizer())
''',
        encoding="utf-8",
    )
    (package / "landscapes" / "fixture.py").write_text(
        '''from optimizer_arena.landscapes import register_landscape

class FixtureLandscape:
    name = "fixture-landscape"
    def initialize(self, seed): return None
    def loss(self, params, context=None): return 0.0
    def grad(self, params, context=None): return None
    def gradient_check_cases(self): return ()

register_landscape(FixtureLandscape())
''',
        encoding="utf-8",
    )
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(copied_source)
    script = """
import json
from optimizer_arena.landscapes import iter_landscapes
from optimizer_arena.optimizers import iter_optimizers
print(json.dumps({
    "optimizers": [item.name for item in iter_optimizers()],
    "landscapes": [item.name for item in iter_landscapes()],
}))
"""

    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    discovered = json.loads(completed.stdout)
    # Completed package modules also register, so require the fixtures to be
    # discovered alongside them in deterministic sorted order.
    assert "fixture-optimizer" in discovered["optimizers"]
    assert "fixture-landscape" in discovered["landscapes"]
    assert discovered["optimizers"] == sorted(discovered["optimizers"])
    assert discovered["landscapes"] == sorted(discovered["landscapes"])
