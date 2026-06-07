from pathlib import Path

from transformer_model_lab.experiment import run_baseline


if __name__ == "__main__":
    run_baseline(Path("experiments/baseline"))
    print("Wrote experiments/baseline/metrics.csv and attention_trace.json")

