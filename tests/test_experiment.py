from pathlib import Path

from transformer_model_lab.experiment import run_baseline


def test_transformer_baseline_runs(tmp_path: Path) -> None:
    result = run_baseline(tmp_path)
    assert 0.0 <= result["accuracy"] <= 1.0
    assert 0.0 <= result["f1"] <= 1.0
    assert (tmp_path / "metrics.csv").exists()
    assert (tmp_path / "attention_trace.json").exists()

