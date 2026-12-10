# Edge AI Security Evaluation

A reproducible portfolio prototype for evaluating adversarial robustness and
lightweight defenses in a small neural network, with an additional
prompt-injection regression baseline for LLM applications.

Built by Mingxi Nie in December 2026.

## What this project does

- Trains a NumPy MLP on synthetic 8x8 image patterns.
- Attacks the model with white-box FGSM adversarial examples.
- Compares three defenses: input quantization, image smoothing, and
  adversarial training.
- Measures model size and local CPU inference latency for resource-aware
  evaluation.
- Evaluates a transparent prompt-injection screen on malicious and benign
  prompt cases.

## Results

Dataset: 1,125 training samples and 375 test samples. Model: 64-32-3 MLP with
2,179 parameters. Clean accuracy: 100%.

| FGSM epsilon | Baseline | Quantization | Smoothing | Adversarial training |
|---:|---:|---:|---:|---:|
| 0.00 | 100.0% | 100.0% | 55.5% | 100.0% |
| 0.03 | 100.0% | 100.0% | 48.3% | 100.0% |
| 0.06 | 98.4% | 97.9% | 41.6% | 100.0% |
| 0.10 | 59.5% | 52.8% | 36.8% | 100.0% |
| 0.15 | 13.1% | 15.5% | 32.3% | 88.0% |
| 0.20 | 0.8% | 1.1% | 30.1% | 35.5% |

![Robustness sweep](results/robustness_chart.svg)

The prompt-injection rule screen reached 100% precision, recall, and F1 on
20 hand-written cases. That result is a regression baseline, not evidence of
production LLM security.

## Run

```bash
pip install -r requirements.txt
python3 src/evaluate.py
python3 tests/run_smoke.py
```

Generated outputs are written to `results/`:

- `RESULTS.md`: readable experiment summary
- `results.json`: machine-readable metrics
- `robustness_sweep.csv`: epsilon sweep
- `robustness_chart.svg`: accuracy chart

## Repository structure

```text
.
├── README.md
├── requirements.txt
├── results/
│   ├── RESULTS.md
│   ├── results.json
│   ├── robustness_chart.svg
│   └── robustness_sweep.csv
├── src/
│   └── evaluate.py
└── tests/
    ├── run_smoke.py
    └── test_smoke.py
```

## Limitations

- Synthetic data; results do not estimate real product performance.
- FGSM is a first-order white-box attack, not a complete robustness audit.
- The prompt screen is a transparent rule baseline, not a production guardrail.
- No Qualcomm hardware, QAIRT, Hexagon-MLIR, AIMET, PyTorch, or TensorFlow
  was used in this prototype.
