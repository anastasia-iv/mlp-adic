# A1 — Ultrametric structure of Transformer gradients

Вещественный `ultrametric-inspired / p-adic-indexed hierarchical preconditioner`.
Это отдельный проект, не продолжение модульной арифметики `padic_nn`.
H1 (структура), H2 (аппроксимация second moment) и H3 (обучение) пока **не подтверждены**.

Для Qwen2.5-0.5B подготовили 32 768 обучающих последовательностей, 64 для калибровки и по 256 для валидации и теста.
На CPU прошли 59 тестов, ещё 5 пропущены. Проверку Stage 0 на GPU приостановили из-за ограничения дискового пространства. Сравнение с AdamW ещё не проводилось.

Код обучает настоящие `q_proj`/`k_proj` Qwen Base: основной режим
`dense_selected`; дополнительные PEFT `fixed_A` и `train_AB`.
Проверены CPU-тесты маленькой настоящей архитектуры Qwen2, включая training,
диагностику, точный token budget и interrupted/resume. Это не результат на Qwen 0.5B.

## Установка на кластере

Ветка: `experiment/ultrametric-transformer-a1`; перед удалённым clone она должна
быть закоммичена и опубликована. Работать далее из `mlp-adic/ultrametric-transformer`.
Python 3.12 рекомендован и необходим для закреплённого Distributed Shampoo.

```bash
git clone --branch experiment/ultrametric-transformer-a1 git@github.com:anastasia-iv/mlp-adic.git
cd mlp-adic/ultrametric-transformer
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -c constraints-tested.txt -e '.[test,plots]'
python -m pip check
export CUDA_VISIBLE_DEVICES=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
```

Физическая GPU 1 после маскирования имеет логическое имя `cuda:0`.
CUDA 12.8 wheel должен подходить драйверу кластера; при другой сборке повторить
все device-specific проверки. `constraints-tested.txt` фиксирует критические
версии, но не является hash-lock всех транзитивных зависимостей/CUDA.

## Четыре основных CLI-этапа

1. Среда и математика (первый dry-run получает только маленький config.json):

```bash
python scripts/check_environment.py --config configs/qwen05_diagnostic.yaml --dry-run
CUDA_VISIBLE_DEVICES='' python -m pytest -q
python scripts/verify_math.py --device cpu
```

2. Одна неизменяемая выборка FineWeb-Edu `sample-10BT`:

```bash
python scripts/prepare_data.py --config configs/qwen05_diagnostic.yaml
```

Закреплены HF SHA модели/токенизатора и датасета в
[source_audit.json](reports/source_audit.json). Не перезаписывать cache между
оптимизаторами/seed. По умолчанию: 32768 train sequences, 64 calibration,
256 validation, 256 test; длина 1024. Calibration: один chunk на документ,
не пересекающиеся половины A/B, полностью исключена из optimizer stream.
Split определяется нормализованным content hash, проверяются и document ID,
и hash. Train идёт seeded epoch-permutation; cursor воспроизводится при resume.
Cache RAM-resident; для этих объёмов нужен запас нескольких GB host RAM.
Manifest schema v1 содержит объединённый SHA256 токенизатора, хеши всех четырёх
тензорных файлов и проверяемые счётчики токенов. Неполные старые кэши не
мигрируются молча и не удаляются. Для нового каталога используйте, например,
`--data-dir data_cache/qwen05_v1` при подготовке и во всех последующих командах.

3. Stage 0 и общая AdamW-траектория для структурной диагностики:

```bash
python scripts/regression.py --config configs/qwen05_diagnostic.yaml --output reports/results/qwen05_stage0.json
python scripts/run_experiment.py --config configs/qwen05_diagnostic.yaml --stop-after-steps 200
python scripts/diagnose_structure.py --config configs/qwen05_diagnostic.yaml --trajectory latest --output reports/results/qwen05_stage2.json
```

`regression.py` — дорогая явная проверка pretrained Qwen: math на выбранном
device, затем 100 шагов против 50 + resume до 100 для FP32 и BF16.
Она не запускается из pytest. `latest` выбирает только совместимый AdamW-run
с checkpoints 0/100/200; произвольная другая модель не подставляется.
До серии прочитать `reports/results/qwen05_stage2.md`: отрицательный gate
означает, что массовая настройка и масштабирование не рекомендуются.

4. Pilot: сначала план ресурсов, затем только после проверки Stage 0/2:

```bash
python scripts/run_experiment.py --config configs/qwen05_dense_pilot.yaml --dry-run
python scripts/run_experiment.py --config configs/qwen05_dense_pilot.yaml --stop-after-steps 100
python scripts/run_experiment.py --config configs/qwen05_dense_pilot.yaml --resume latest
python scripts/aggregate_results.py --plots
```

`--stop-after-steps` — абсолютная точка остановки, не изменение schedule/budget.
Вторая команда сохраняет `last.pt`; третья продолжает до исходного бюджета.
Параметры, RNG, Adam moments, row operators, cursor и token counters сохраняются.
Resume требует неизменённых разрешённого config, кода и cache. Загружать
pickle checkpoints можно только из доверенного локального источника.
Диагностика проверяет source/data SHA, checksum, реальные шаги и формы весов
каждого checkpoint. После resume графики объединяют родительскую и дочернюю
истории. При переносе результатов сохраняйте родительские run-каталоги с их
checkpoint-файлами рядом с дочерними: абсолютные пути имеют переносимый fallback.
`--resume latest` выбирает только незавершённый совместимый run; уже завершённый
бюджет повторно не засчитывается. Серии разных GPU/software группируются отдельно.

## Контроли и равный pilot-search

`python scripts/plan_sweep.py --config configs/qwen05_dense_pilot.yaml`
печатает JSON с 78 командами (не выполняет их). Это дорогая серия, не smoke test.
Каждый optimizer/control получает три LR trials с одинаковым token budget;
для SGD/Muon/SOAP диапазоны LR отличаются от Adam, число trials одинаково.
Если лучший LR на границе — одинаково расширить выделенный бюджет настройки,
не объявлять нетюнингованный SGD сильным сравнением.

Основные CLI-переключатели:

```bash
python scripts/run_experiment.py --config configs/qwen05_dense_pilot.yaml --tree balanced_gradient_tree --dry-run
python scripts/run_experiment.py --config configs/qwen05_dense_pilot.yaml --tree contiguous_haar_tree --dry-run
python scripts/run_experiment.py --config configs/qwen05_dense_pilot.yaml --tree random_tree --tree-seed 3 --dry-run
python scripts/run_experiment.py --config configs/qwen05_dense_pilot.yaml --tree diagonal_budget --dry-run
python scripts/run_experiment.py --config configs/qwen05_dense_pilot.yaml --tree identity --dry-run
python scripts/run_experiment.py --config configs/qwen05_dense_pilot.yaml --optimizer sgd --weight-decay 0 --lr 0.1 --dry-run
```

Для каждого из `ultra_sgd`, `ultra_adamw`: identity, natural RoPE, learned,
Haar, random seeds 0–4, diagonal, diagonal_budget, head_block.
`head_block` после per-head trace normalization математически identity.
`diagonal` имеет m коэффициентов, `diagonal_budget` — L+1; разницу не скрывать.
SGD-контроли используют wd=0: у torch SGD coupled decay, у UltraSGD decoupled.
`--match-update-rms` сохраняет норму исходного SGD/Adam направления до decay;
для парного обычного baseline это identity-операция. Это отдельная абляция.
Полный row-matrix inverse допускается только в diagnostic stage и не имеет
той же стоимости. Деревья fixed-топологии используют streaming band statistics
O(Lmd), learned/diagonal/full — явный CPU FP64 C; полная межголовная диагностика
тоже намеренно дороже и не выполняется в каждом training step.

## Qwen 1.5B и LoRA

Сначала отдельно подготовить cache и положительную структурную проверку 1.5B:

```bash
python scripts/prepare_data.py --config configs/qwen15_diagnostic.yaml
python scripts/regression.py --config configs/qwen15_diagnostic.yaml --output reports/results/qwen15_stage0.json
python scripts/run_experiment.py --config configs/qwen15_diagnostic.yaml --stop-after-steps 200
python scripts/diagnose_structure.py --config configs/qwen15_diagnostic.yaml --trajectory latest --output reports/results/qwen15_stage2.json
python scripts/run_experiment.py --config configs/qwen15_dense_confirm.yaml --dry-run
```

Только после положительных проверок и выбора LR по pilot validation:

```bash
for seed in 71 72 73; do
  python scripts/run_experiment.py --config configs/qwen15_dense_confirm.yaml --seed "$seed" --environment-gate reports/results/qwen15_stage0.json --structure-gate reports/results/qwen15_stage2.json
done
```

Это 10,485,760 loss tokens на seed. Код блокирует confirm/10M+ без сертификатов
того же кода, model/cache и GPU/software environment. Gate — операционное
решение, не доказательство H1. В примере LR остаётся стартовым: перед финальной
серией зафиксировать выбранный LR и равнобюджетные контрольные конфигурации.

```bash
python scripts/run_experiment.py --config configs/qwen15_lora_exploratory.yaml --dry-run
python scripts/run_experiment.py --config configs/qwen15_lora_exploratory.yaml --mode train_AB --rank 32 --lora-alpha 32 --dry-run
```

`fixed_A`: A имеет ортонормированные строки, B начинается с нуля, обучается
только B. `train_AB`: та же инициализация, обучаются A/B; head operator только
на B, для A обычный SGD/AdamW. Gauge-инвариантность не заявляется.
Фиксировать rank/alpha/targets/mode между сравниваемыми методами.

## Внешние baseline и артефакты

[Аудит источников](reports/literature_and_repos.md) содержит commit/license/API
и ограничения. Muon берётся из torch 2.10; SOAP/Shampoo/PoLoRA/LoRA-RITE требуют
отдельного чистого checkout на проверенном SHA и `--baseline-repo`.
Нет silent fallback. LoRA-RITE требует отдельной проверки лицензии и пока
не поддерживает доказанно эквивалентное resume. У PoLoRA добавлена только
сериализация отсутствующего upstream `pair_state`; wd должен быть 0.

Например, SOAP (после успешных Stage 0/2):

```bash
git clone https://github.com/nikhilvyas/SOAP.git external-baselines/SOAP
git -C external-baselines/SOAP switch --detach a1e553530fde97d0e6b307d7c82ac6d38b072340
python scripts/run_experiment.py --config configs/qwen05_soap_pilot.yaml --baseline-repo external-baselines/SOAP --dry-run
python scripts/run_experiment.py --config configs/qwen05_dense_pilot.yaml --optimizer muon --lr 0.01 --dry-run
```

Для Shampoo и PoLoRA есть `qwen05_shampoo_pilot.yaml` и
`qwen15_polora_exploratory.yaml`; checkout соответствующих URL/SHA из аудита,
затем тот же `--baseline-repo`. После прочтения BSD-style LICENSE Shampoo
потребует явный `--baseline-license-reviewed` (API SPDX не распознал лицензию).
Отдельная pip-установка кода SOAP/PoLoRA не нужна: импорт идёт из checkout.
Не добавлять в него непроверенные исходники. Для неизвестных root license у
LoRA-RITE/RiemanianFinetune этот флаг не заменяет выяснение условий upstream.

Run содержит resolved config, версии, git/status, fingerprint кода, cache hash,
JSONL losses/tokens/time, λ/gains, update RMS/norm/cosine, calibration/optimizer
time, peak allocated VRAM, checkpoints и checksums. `elapsed` включает обучение,
калибровку, eval и checkpoints; setup/download и финальная запись отчёта выделены.
FLOPs — только явно подписанный proxy, не измеренные аппаратные FLOPs.
`aggregate_results.py --plots` строит восемь графиков из логов, LR selection
по final validation, seed mean/std/bootstrap и парные сравнения. Незавершённые
run не считаются результатом полного token budget. По одним loss-tokens нельзя
заявлять equal-compute; нужно отдельно сопоставлять реальные wall/cost curves.

Подробности: [математика](reports/math_notes.md),
[протокол и ограничения](reports/experimental_protocol.md),
[выполненные проверки](reports/implementation_checks.md),
[соответствие приёмочным требованиям](reports/acceptance.md).
Внешний WikiText-103 и downstream lm-eval пока не интегрированы в готовый loop;
они опциональны и не подменяют validation. Пересечение с исходным pretraining
Qwen данным кодом установить невозможно.
