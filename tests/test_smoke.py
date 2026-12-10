import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from evaluate import MLP, accuracy, evaluate_prompt_screen, fgsm, make_patterns


def test_model_learns_and_attack_runs():
    x, y = make_patterns(n_per_class=80, seed=7)
    model = MLP(seed=7)
    model.train(x, y, epochs=120)
    assert accuracy(model, x, y) > 0.80
    attacked = fgsm(model, x, y, 0.10)
    assert attacked.shape == x.shape
    assert attacked.min() >= 0 and attacked.max() <= 1


def test_prompt_screen():
    result = evaluate_prompt_screen()
    assert result["cases"] == 20
    assert result["recall"] >= 0.90
