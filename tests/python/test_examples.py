"""The Python examples run to completion (each checks its own results).

torch_mnist_lenet.py downloads MNIST and is not run here; of compiled_training/ (a GPU
benchmark), train.py runs on its small problem on the CPU; gradient_checks/ runs in full.
"""

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "python"
# The sdist ships the tests without the examples.
pytestmark = pytest.mark.skipif(not EXAMPLES.is_dir(), reason="no examples next to the tests")
NEEDS = {
    "numpy_fit.py": "numpy",
    "sklearn_classifier.py": "sklearn",
    "jax_losses.py": "jax",
    "torch_ce_target_gradient.py": "torch",
    "torch_drop_in_cross_entropy.py": "torch",
    "torch_losses_tour.py": "torch",
    "torch_distillation.py": "torch",
    "accuracy_inputs.py": "torch",
    "gradient_checks/check_training_run.py": "torch",
    "gradient_checks/check_custom_loss.py": "torch",
}


def test_every_example_is_listed():
    scripts = {*EXAMPLES.glob("*.py"), *EXAMPLES.glob("gradient_checks/*.py")}
    assert {p.relative_to(EXAMPLES).as_posix() for p in scripts} == {*NEEDS, "torch_mnist_lenet.py"}


@pytest.mark.parametrize("script", sorted(NEEDS))
def test_example_runs(script: str):
    if importlib.util.find_spec(NEEDS[script]) is None:
        pytest.skip(f"{script} needs {NEEDS[script]}")
    result = subprocess.run(
        [sys.executable, str(EXAMPLES / script)],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-4000:]


@pytest.mark.parametrize("framework", ["torch", "jax"])
def test_compiled_training_trains_on_the_small_problem(framework: str):
    needs = ["torch"] if framework == "torch" else ["jax", "optax"]
    for name in needs:
        if importlib.util.find_spec(name) is None:
            pytest.skip(f"needs {name}")
    script = EXAMPLES / "compiled_training" / "train.py"
    command = [sys.executable, str(script), "--small", "--steps", "20", "--device", "cpu"]
    result = subprocess.run(
        [*command, "--framework", framework],
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-4000:]
