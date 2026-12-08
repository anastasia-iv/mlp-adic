# Реально выполненные проверки — 2026-12-08

## Среда и исходники

Python 3.12.3, torch runtime **2.10.0+cu128** (package metadata сообщает 2.10.0),
NumPy 2.4.3, PyYAML 6.0.3, Transformers 5.3.0, tokenizers 0.22.2, pytest 9.0.2.
Все тестовые/пробные вычисления с `CUDA_VISIBLE_DEVICES=''`, `OMP_NUM_THREADS=1`.
pytest установлен во временном `/tmp/mlp-adic-a1-test-deps` и подключался через
PYTHONPATH; рабочее окружение пользователя не переустанавливалось.

Базовый HEAD до нового коммита: `2d89281ca765c40189596465c4e4a1071127b651`.
Во время проверок новые B-Probe файлы ещё не были закоммичены. Точная digest
Python-кода, тестов и скриптов для финального P0:

```
34f7b23602520ecdc65165fe046b38e7783db1f89ec8c61105ac333eba785fcf
```

Она не включает docs/configs; training дополнительно связывает resolved config
и feature cache через checkpoint identity. При новом запуске пишется актуальный
git SHA и source hash, не старый baseline из этой заметки.

## Финальный P0

Из `padic-b-probe/` выполнено:

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 \
  PYTHONPATH=/tmp/mlp-adic-a1-test-deps \
  python scripts/verify_math.py --output results/p0_acceptance_20261208
```

Реальный вывод:

```
........................................................................ [ 84%]
.............                                                            [100%]
85 passed in 6.29s
```

pytest.log и certificate.json лежат в локальном gitignored `results/p0_acceptance_20261208/`.
Это CPU evidence, не CUDA correctness и не результат pretrained Qwen.

Проверены: все малые тройки и ring isometries, grid p={2,3,5}/L={2,3,4}
(большие кольца — sampled triples), independent rational/exhaustive expected
moments/MSE, one-hot zero-loss teacher, FP64 logits gradcheck, FP32 parity,
nonbinary/unbalanced valid trees, representability ceiling, dataset isolation,
padding gradients, baseline parameter matching и graph-path separation.
Pipeline tests обучают маленькие synthetic probes всех шести методов,
проверяют типовые controls, source/cache tampering, one-time test-lock,
побитное resume и recovery из atomic epoch snapshot после имитации обрыва.
Дополнительно проверены Jacobian expmap в нуле (должен быть identity, не 0)
и отказ probability/hard-decode API при составном основании.

Tiny Qwen2Model с 2 blocks и random weights создан на CPU, без Hub downloads:
embedding state index 0, final RMSNorm state, padding/batching и отсутствие
future-prefix изменения проверены. Это API test, не pretrained 0.5B extraction.

## Сквозные команды

Реально выполнены make_synthetic.py, train_probe.py, select_probe.py,
evaluate_probe.py, geometry.py и evaluate_fixed.py на synthetic cache.
Финальный train CLI использовал `configs/synthetic_smoke.yaml`, 3 эпохи:

```
epoch=1/3 train=0.226245 validation_depth_mae=1.4 best=1.4
epoch=2/3 train=0.123926 validation_depth_mae=1.4 best=1.4
epoch=3/3 train=0.043139 validation_depth_mae=0.5 best=0.5
```

Это только functional smoke. Он не заявляется как оптимально восстановленная
иерархия или качественный результат о Transformer. Exact zero teacher в P0
проверяется отдельной ручной one-hot конструкцией, не качеством этих трёх эпох.

## Настоящие данные и tokenizer, без весов LLM

В `/tmp/mlp-adic-bprobe-sources-OaOQdw/` получен официальный UD r2.19, затем
выполнен prepare_ud.py на зафиксированном SHA. Полные исходные SHA256 и окончательные
размеры находятся в [data_and_licenses.md](data_and_licenses.md). Повторная
подготовка после детерминированной сортировки IDs: 7028 train, 2484 calibration,
1583 validation, 1670 test. Изменение train/calibration на 2 записи относительно
раннего smoke — следствие детерминированного выбора дубликатов до hash doc split.

Скачан только настоящий Qwen0.5B tokenizer по immutable SHA (не model weights).
audit_alignment.py выполнен на ВСЕМ retained corpus; accepted 6242/2209/1441/1529,
1344 tokenizer ambiguity exclusions. Последний аудит успешно выполнен offline
из local snapshot: это дополнительно проверило исправление лишнего Hub metadata
request в Transformers 5.3. Full alignment JSON и примеры сохранены в /tmp,
а исходные тексты не вендорятся в git.

audit_sources.py реально повторно проверил все четыре SHA256 из source_audit.json:
H&M probe/loss/license и PoincareProbe hyper.py. Это чтение/сверка источников,
не запуск всего их upstream training stack.

## Регрессия предыдущих экспериментов

- Root `python scripts/run_math_tests.py`: **52 tests, 2 skipped** (50 passed).
  CUDA и SageMath проверки пропущены, не объявляются успешными.
- `ultrametric-transformer/`: **59 passed, 5 skipped**. Четыре пропуска — optional
  upstream checkout baselines, один — явная CUDA проверка.
- Python compileall завершился без ошибок; staged whitespace check выполняется
  перед коммитом. Существующие исходники A1/D не изменены.
- Offline wheel build (`pip wheel --no-index --no-build-isolation --no-deps`)
  успешно завершился. Отдельно проверено, что ВСЕ Python-файлы src/tests/scripts
  включены в git index; downloaded data/cache/results не попадают в коммит.
- Парный report.py CLI также выполнен на synthetic p-adic/Euclidean smoke;
  это проверка report schema/bootstrap, не scientific comparison.

## Чего не делали

Не загружали pretrained Qwen weights, не извлекали их hidden states, не запускали
GPU/P3/P4/P5 scientific sweep. Нет claim о throughput A100, energy, accuracy на
реальном UD или преимуществе p-adic probe. Все такие значения должны появиться
только после будущих реальных запусков по README и протоколу метрик.
