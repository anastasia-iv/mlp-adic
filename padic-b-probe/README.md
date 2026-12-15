# B-Probe: конечные p-адические адреса для frozen structural probing

Самостоятельный Python-подпроект в ветке `experiment/padic-structural-probing`.
Не зависит от `padic_nn` и `ultraopt`. Это **вещественный probe** над frozen
hidden states, не native p-adic LLM и не B-Op. Наличие обученного дерева само
по себе не доказывает особую геометрию LLM.

## Результаты на UD English-EWT

По признакам 12-го слоя замороженной Qwen2.5-0.5B оценивали глубину общего предка двух слов в дереве зависимостей. Глубину ограничили четырьмя уровнями. Для троек слов с единственной ближайшей парой измеряли, как часто модель выбирает эту пару.

Валидация включала 192 предложения из 122 документов. Для каждого варианта обучили одну модель с `seed=0` и выбрали эпоху по валидации. Тестовую выборку для оценки не использовали.

| Представление | Средняя абсолютная ошибка глубины ↓ | Точность выбора пары ↑ |
|---|---:|---:|
| p = 2 | 0,856 | 64,7% |
| p = 3 | 0,538 | 57,9% |
| p = 5 | **0,406** | 57,7% |
| Двоичное дерево | 0,856 | 64,7% |
| Евклидово | 0,429 | 70,1% |
| Модель Пуанкаре | 0,418 | **72,1%** |

Предсказания при `p=2` совпали с двоичным деревом. При переходе от `p=2` к `p=5` доля деревьев, которые можно точно представить, выросла с 1,6% до 49,5%. Это ограничивает выводы о влиянии самого основания кода.

На калибровочной выборке нормированный ультраметрический дефект признаков слоя 12 составил 0,0463, у случайных векторов — 0,0165. Малый дефект сам по себе не подтверждает синтаксическую структуру.

См. [проверки](docs/implementation_checks.md) и [ограничения](docs/limitations_and_negative_results.md).

## Окружение

Команды ниже выполняются из `mlp-adic/padic-b-probe`.
Нужны Python >=3.10, CUDA PyTorch >=2.6 под драйвер кластера, NumPy, PyYAML.

```bash
cd mlp-adic/padic-b-probe
source ../.venv/bin/activate  # либо собственное существующее окружение
python -m pip install -e '.[extract,test,plots]'
python -m pip check
```

Скрипты запускаются **без editable install**: сами добавляют `src/` в import path.
Это полезно на offline compute node, где pip build isolation пытается скачать
setuptools. Зависимости всё равно должны быть установлены заранее. Для offline
editable install при уже имеющихся setuptools>=68 и wheel:

```bash
python -m pip install --no-index --no-build-isolation --no-deps -e '.[extract,test,plots]'
```

## P0: сначала CPU-верификация

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 python scripts/verify_math.py --output results/p0
```

Полученный `results/p0/certificate.json` обязателен для extraction/training.
При изменении Python-кода, тестов или версии torch повторить P0 в новом каталоге.
Это CPU certificate, **не** CUDA correctness/скоростной сертификат Stage II D.
Независимый reference написан заново: два `.py` приложения, упомянутые в ТЗ,
не были доступны. Их оригинал не подменён выдуманной копией.

Необязательный полностью CPU smoke сквозного pipeline:

```bash
CUDA_VISIBLE_DEVICES='' python scripts/make_synthetic.py --output cache/synthetic
CUDA_VISIBLE_DEVICES='' python scripts/train_probe.py \
  --config configs/synthetic_smoke.yaml --cache cache/synthetic \
  --math-certificate results/p0/certificate.json --device cpu --output results/synthetic
```

Этот synthetic teacher не является доказательством структуры реальных hidden states.

## P1: UD и frozen Qwen

На машине с сетью получить зафиксированный релиз, не mutable master:

```bash
git clone --branch r2.19 --depth 1 \
  https://github.com/UniversalDependencies/UD_English-EWT.git external/UD_English-EWT
git -C external/UD_English-EWT rev-parse HEAD
# Должно быть: 6b021622f3ab7902730f313fa5955a8b8cdd52b8
CUDA_VISIBLE_DEVICES='' python scripts/prepare_ud.py --checkout external/UD_English-EWT

# Только tokenizer, CPU; --allow-download разрешает сеть явно.
CUDA_VISIBLE_DEVICES='' python scripts/audit_alignment.py \
  --config configs/qwen05_extract.yaml --allow-download \
  --output results/tokenization_alignment.json
```

Фильтрация MWT, неоднозначных offsets, дубликатов и document overlap меняет
стандартный UD split! Размеры и все исключения сохраняются в manifest.
Calibration выделяется по hash документов только из train. Normalizer на нём
не обучается: его статистики берутся строго из оставшегося train.
Данные/лицензии: [протокол](docs/data_and_licenses.md).

На выделенной compute node (если scheduler не назначил свою маску):

```bash
export CUDA_VISIBLE_DEVICES=3
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1
export PYTHONHASHSEED=0

python scripts/extract_qwen.py --config configs/qwen05_extract.yaml \
  --math-certificate results/p0/certificate.json \
  --device cuda:0 --allow-download --output cache/qwen05_pilot
```

Физическая GPU3 становится логической `cuda:0`. По умолчанию extraction offline;
без `--allow-download` требуется заранее перенесённый HF snapshot. Скачивание
весов выполняется только этой явно запрошенной командой. Для untrained-model
контроля отдельно использовать `configs/qwen05_untrained_extract.yaml` и новый cache.
Extraction FP32/eager, frozen/eval/no_grad; без chat template. Семь слоёв выбираются
из фактического config; для 0.5B ожидаются `[0,4,8,12,16,20,24]`, но это проверяется,
а не используется вместо чтения модели. Последний state — после final RMSNorm.
Cache: проверки SHA256, полный alignment report, padding и causal-prefix audit.

## P2: немаркированная геометрия

```bash
python scripts/geometry.py --config configs/geometry_frozen.yaml \
  --cache cache/qwen05_pilot --math-certificate results/p0/certificate.json \
  --output results/geometry
```

Анализ идёт на calibration: Euclidean triple defect, single-linkage cophenetic
distortion, Spearman и distance concentration. Для average-linkage заранее
создать отдельный конфиг. Token shuffle сохраняет геометрию облака и не должен
считаться независимым положительным H0-контролем; он полезен для H1 alignment.

## P3: один supervised probe

```bash
python scripts/train_probe.py --config configs/ud_lca_probe_p2.yaml \
  --cache cache/qwen05_pilot --math-certificate results/p0/certificate.json \
  --device cuda:0 --output results/p3_p2_layer12_seed0
```

Аналогично конфиги p3/p5. По умолчанию primary — **truncated cophenetic-depth MAE
при общем `depth_cap=4`**, одинаковом между p; `rho=0.5` также фиксирован. Не менять
cap после просмотра test. При L<4 явно выбрать меньший cap для ВСЕХ сравниваемых
моделей. Full-distance MSE, collision rate и representability обязательны рядом
с primary; depth cap не превращает глубокое/небинарное дерево в представимое.
Цифры условно независимы, loss ровно `E[(D-rho^depth)²]`; inference — integer
argmax codes. Пары — все различные unordered пары внутри предложения, вес
предложений одинаковый. STE/Gumbel не используются.

## P4: baselines, controls, screening и confirmation

Каждый baseline запускается отдельно той же командой `train_probe.py`:

- `configs/controls_euclidean.yaml`, `controls_poincare.yaml`, `controls_tree.yaml`:
  **тот же cophenetic target**, одинаковые trainable parameter counts.
- `configs/controls_hewitt_manning.yaml`: **graph-path**, squared L2, L1 objective,
  MST/UUAS. Это другая задача; её score не сравнивать с cophenetic MSE.
- `representation: position/length/random/shuffle/word_identity/frequency` и
  `labels: label_permutation/shape_tree/word_type` — явные отдельные контроли.

Генератор пишет план, но НЕ запускает GPU grid:

```bash
python scripts/run_controls.py --base configs/ud_lca_probe_p2.yaml \
  --mode controls --layers 0 4 8 12 16 20 24 --seeds 0 1 2 \
  --cache cache/qwen05_pilot --math-certificate results/p0/certificate.json \
  --output results/control_plan
```

`--mode screen` даёт p/L/rank grid; `--mode confirm --seeds 0 1 2 3 4` — пять seeds
ОДНОЙ заранее locked конфигурации. Не выбирать слои отдельно на test каждого seed.
Ранги 16/32/64; `2^8`, `3^5`, `5^4` — **не равноёмкие** коды (8/7.92/9.29 бит).
Parameter-matched continuous baselines НЕ bit-matched compression baselines.
Обычный p-арный tree control математически идентичен digit model: преимущество
над его точной изометрической копией ожидать нельзя.

Для zero-fit balanced/contiguous/random tree диагностики (только calibration):

```bash
python scripts/evaluate_fixed.py --config configs/ud_lca_probe_p2.yaml \
  --cache cache/qwen05_pilot --math-certificate results/p0/certificate.json \
  --output results/fixed_controls
```

## Выбор checkpoint и test ровно один раз

Сначала зафиксировать метод/слой/гиперпараметры на validation. Команда выбора
принимает только один метод, control, seed и общий cache/набор предложений:

```bash
python scripts/select_probe.py results/p3_p2_layer12_seed0 \
  --output results/selection_padic_seed0.json
python scripts/evaluate_probe.py --selection results/selection_padic_seed0.json \
  --math-certificate results/p0/certificate.json --device cuda:0
```

Для каждого заранее заявленного baseline и seed фиксировать собственную selection.
Не отдавать selector все методы вместе: это скрыло бы отрицательные baseline results.
После test-lock повторный test запрещён, даже если процесс упал: ручное расследование
требует отдельного протокола, не удаления lock ради удобного результата.

```bash
python scripts/report.py --run results/p3_p2_layer12_seed0 \
  --baseline results/euclidean_layer12_seed0 --metric depth_mae \
  --unit document --output results/paired_seed0.json

python scripts/aggregate_seeds.py results/confirm_seed0 results/confirm_seed1 \
  results/confirm_seed2 results/confirm_seed3 results/confirm_seed4 \
  --output results/seed_summary.json
```

Bootstrap по документам/предложениям, не зависимым парам. Holm utility доступна
для заранее определённого семейства сравнений. CI одной seed — не CI всех seeds.
См. [метрики и статистику](docs/metrics_protocol.md).

## Resume и перенос

Для паузы на границе эпохи есть `--stop-after-epoch 1`; для продолжения повторить
исходную команду с `--resume`, тем же output/config/cache. CPU-тест проверяет
побитное совпадение. Atomic epoch snapshots позволяют восстановить последнюю
полную эпоху после обрыва; недописанные epoch dirs игнорируются. Работа после
последней полной эпохи повторяется. Нельзя запускать два процесса на один output.
Не менять код/cache/torch между частями. Перенос CPU→CUDA посреди run запрещён.
`last.pt` с RNG/optimizer — доверенный локальный checkpoint, не произвольный файл
из интернета. Все новые runs требуют нового каталога.

## P5 и границы

После shortlist и пяти seeds — `configs/qwen15_confirm.yaml` для отдельного
extraction, затем тот же probe pipeline с заранее выбранными слоями/параметрами.
Полный retained corpus вместо pilot надо запросить явно (`max_sentences_per_split: null`).
Нет автоматического перехода к дорогому P5/B-Op. WordNet/SemCor, BERT, MDL,
directed/labeled Polar, energy metering и полный controlled-stimuli benchmark
не реализованы; UAS/LAS не выдаются. [Приёмка и открытые пункты](docs/limitations_and_negative_results.md).
