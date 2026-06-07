from __future__ import annotations

from pathlib import Path

from .experiment import run_baseline


def main() -> None:
    result = run_baseline(Path("experiments/baseline"))
    print("accuracy,f1,threshold,vocab_size,train_examples,valid_examples")
    print(
        f"{result['accuracy']},{result['f1']},{result['threshold']},"
        f"{int(result['vocab_size'])},{int(result['train_examples'])},{int(result['valid_examples'])}"
    )


if __name__ == "__main__":
    main()
