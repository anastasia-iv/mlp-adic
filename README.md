# mlp-adic

[C · Сжатие KV-кэша](padic-kv-codec/README.md) — в пилоте RULER кодек C1 сохранил 8 из 8 ответов и уменьшил размер кэша с таблицами на 7,8%.

[B · Синтаксические деревья](https://github.com/anastasia-iv/mlp-adic/blob/experiment/padic-structural-probing/padic-b-probe/README.md) — на валидации минимальную ошибку глубины показал вариант `p=5` (0,406).

[A1 · Градиенты Qwen](https://github.com/anastasia-iv/mlp-adic/blob/experiment/ultrametric-transformer-a1/ultrametric-transformer/README.md) — данные подготовлены, проверка на GPU приостановлена на этапе Stage 0.

[D · Stage II](https://github.com/anastasia-iv/mlp-adic/blob/experiment/native-padic-stage2/README.md) — при случайной инициализации порог точности G1 не достигнут.

## Native p-adic neural-network experiments

This branch contains an exact, finite-precision research implementation of
neural-network building blocks over

\[
R_L=\mathbb Z/p^L\mathbb Z.
\]

It does **not** treat a residue modulo `p**L` as a complete p-adic number, and
it does not silently replace native arithmetic with floating-point
activations or autograd.  The first experiment isolates a precise
architectural question:

> Scalar compatible activations separated by affine maps are affine modulo 2,
> whereas a bilinear gate can implement AND/NAND exactly.

The package also includes exact Mahler and van der Put scalar functions, an
explicit digitwise T-function representation, precision-commutation checks,
overflow-guarded PyTorch integer operations, and small discrete-search
benchmarks.

## Quick start

Python 3.10+ is sufficient for the reference backend; PyTorch is optional.

```bash
python scripts/run_math_tests.py
PYTHONPATH=src python -m padic_nn.experiments.math_oracles
PYTHONPATH=src python -m padic_nn.experiments.architecture_compare \
  --config configs/experiment_polynomial.yaml
PYTHONPATH=src python -m padic_nn.experiments.sequence_pilot
PYTHONPATH=src python -m padic_nn.experiments.tabular_pilot
```

The experiment command writes a self-contained run under `results/` with its
configuration, environment, metrics and checksums.  See
[`docs/notation_and_proofs.md`](docs/notation_and_proofs.md) for the exact
claims and [`docs/known_limitations.md`](docs/known_limitations.md) before
interpreting the output.

## Scope

Implemented now: the mathematically testable core, three discrete search
controls, exhaustive tiny fitting, three-seed synthetic regression/stress
benchmarks, ordinary float/digit/gated controls, a native modular recurrence
pilot, a tested causal polynomial mixer, and an opt-in exact-forward STE.
PyTorch int64 models are checked against the independent bigint backend.

The configuration with float controls requires PyTorch. To run the reference
code in an environment without PyTorch, use `experiment_product.yaml` or
remove `float_controls` from a copied configuration. Installing the package
is optional: `PYTHONPATH=src` works directly from this repository.

Stage C includes a three-seed UCI Iris comparison with train-only encoding,
address/digit ablations, a fixed native readout and four real controls.
Character language modeling, frozen-LLM adapters and `Q_p` remain conditional
later stages. Sage has an executable optional bridge
but is unavailable in this environment. See the
[literature audit](docs/literature_matrix.md),
[benchmark protocol](docs/benchmark_protocol.md), and
[hypothesis register](docs/hypothesis_register.md).

The recorded runs and their limitations are summarized in the generated
[experiment report](docs/experiment_report.md). All seed-level scores,
checkpoints and configuration hashes are kept under `results/`.
