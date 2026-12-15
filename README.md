# mlp-adic

## D · Результаты Stage II

**G0.** На GPU проверен 341 случай, расхождений с эталоном нет.

**G1.** Студент с архитектурой учителя восстанавливал его ответы по обучающим примерам. В таблице приведена средняя точность полного совпадения на тесте по пяти инициализациям.

| Учитель и студент | p, L | Случайные веса | Веса близки к весам учителя |
|---|---|---:|---:|
| Gated, 2 блока | 2, 4 | 32,8% | 100% |
| Gated, 4 блока | 2, 4 | 30,0% | 100% |
| Digit | 2, 4 | 20,3% | 86,6% |
| Polynomial | 3, 3 | 11,9% | 77,2% |

Порог G1 требовал ≥90% в каждом из пяти запусков со случайными весами для двух задач при `p=2, L=4`. Его не прошла ни одна задача. G5 на Iris не запускали.

**G2.** Сравнили оптимизаторы при двух бюджетах на одной задаче Gated с двумя блоками. Указана средняя тестовая точность по пяти случайным инициализациям. При замерах времени на GPU параллельно работали другие задачи.

| Оптимизатор | 8 192 прямых прохода | 300 секунд |
|---|---:|---:|
| Coordinate | 33,4% | 34,7% |
| Block | 24,1% | 42,5% |
| Population | 36,6% | 42,5% |
| Jacobian | 42,5% | 24,4% |
| STE | 31,3% | 32,5% |

**G3.** При поэтапном увеличении точности и в контрольных запусках средняя доля точных ответов на последнем уровне составила 1,25–3,44%. Ни один из 50 запусков не достиг заданного порога на валидации.

**G4.** На последовательностях длины 16, 64 и 256 шагов обученные модели воспроизвели полностью 0% тестовых траекторий. Точное вычисление по формуле дало 100%.

[Протокол и запуск G0–G5](docs/stage2_cluster.md#remote-runbook) · [Первый пилот](docs/experiment_report.md)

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
