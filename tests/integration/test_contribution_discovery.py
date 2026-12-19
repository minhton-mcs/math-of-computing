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
    package = copied_source / "math_of_computing"
    (package / "optimizers" / "fixture.py").write_text(
        '''from math_of_computing.optimizers import register_optimizer

class FixtureOptimizer:
    name = "fixture-optimizer"
    def initialize(self, params): return {}
    def step(self, params, state, gradient_fn, context, action=None): return None

register_optimizer(FixtureOptimizer())
''',
        encoding="utf-8",
    )
    (package / "landscapes" / "fixture.py").write_text(
        '''from math_of_computing.landscapes import register_landscape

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
from math_of_computing.landscapes import iter_landscapes
from math_of_computing.optimizers import iter_optimizers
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
    assert "fixture-optimizer" in discovered["optimizers"]
    assert "fixture-landscape" in discovered["landscapes"]
