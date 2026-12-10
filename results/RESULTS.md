# Edge AI Security Evaluation: Results

## Experiment

- Dataset: Synthetic 8x8 horizontal/vertical/diagonal patterns (1125 train / 375 test)
- Model: NumPy MLP, 64-32-3 (2,179 parameters)
- Clean accuracy: 100.0%
- Local CPU latency: 1.73 ms per 1,000 samples
- Estimated int8 weight storage: 2,179 bytes before scales/metadata

## Robustness sweep

| Epsilon | Attacked | Quantization defense | Smoothing defense | Adversarial training |
|---:|---:|---:|---:|---:|
| 0.00 | 100.0% | 100.0% | 55.5% | 100.0% |
| 0.03 | 100.0% | 100.0% | 48.3% | 100.0% |
| 0.06 | 98.4% | 97.9% | 41.6% | 100.0% |
| 0.10 | 59.5% | 52.8% | 36.8% | 100.0% |
| 0.15 | 13.1% | 15.5% | 32.3% | 88.0% |
| 0.20 | 0.8% | 1.1% | 30.1% | 35.5% |

## Prompt-injection baseline

On 20 hand-written cases, the transparent rule screen reached
precision 100.0%, recall 100.0%, and
F1 100.0%. This is a baseline for regression testing, not evidence
of production LLM security.

## Limitations

- Synthetic data; results do not estimate real product performance.
- FGSM is a first-order white-box attack, not a complete robustness audit.
- Prompt screen is a transparent rule baseline, not a production guardrail.
- No Qualcomm hardware, QAIRT, Hexagon-MLIR, or AIMET was used.
