# C-KV: progressive finite p-adic addresses for real KV

Новый самостоятельный эксперимент в ветке `experiment/progressive-padic-kv`.
Не использует native arithmetic D или probes B. Математическое ядро, C0/C1/C2,
локальные RVQ/PQ/INT2/4/8, Qwen cache и reference pipeline E0–E5 реализованы.

## Результаты пилота E0–E5

В Qwen2.5-0.5B сжимали только слои 0 и 12 из 24. На восьми коротких документах UD English-EWT оценили предсказание 487 токенов. В отдельном задании RULER `niah_single_1` проверили, встречается ли искомое число в ответе. Обе оценки получены на валидации.

| Метод | NLL ↓ | Изменение размера кэша на коротких текстах | Найдено чисел ↑ |
|---|---:|---:|---:|
| Без сжатия | 3,503 | 0% | 8/8 |
| C0 | 3,493 | −5,7% | — |
| C1 | 3,840 | +9,4% | 8/8 |
| C2 | 3,836 | +9,4% | — |
| Равномерное квантование, 4 бита | 4,220 | −5,7% | 5/8 |
| Равномерное квантование, 8 бит | 3,517 | −3,6% | — |
| Residual VQ | 8,119 | +9,4% | 0/8 |

Размер включает KV-тензоры всех слоёв и таблицы кодека. В длинном контексте RULER C1 уменьшил его на 7,8%. При генерации по восемь текстов за раз пиковый расход видеопамяти уменьшился менее чем на 1 МиБ. Ускорения не наблюдалось.

При одинаковом бюджете распределение разрядов по ошибке восстановления KV увеличило NLL на 1,837. Равномерное распределение увеличило NLL на 0,845, случайное — на 0,830.

Начать с [математики](docs/mathematics.md), [протокола](docs/protocol.md),
[аудита источников](docs/literature_audit.md), [ограничений](docs/limitations.md)
и [локальной приёмки](docs/results.md). E6 MLA/E7 kernels — условные этапы,
не готовые реализации. Qwen2.5 — **GQA, не MLA**.

## Окружение и GPU 3

Все команды — из `mlp-adic/padic-kv-codec/`. Python >=3.10; PyTorch >=2.6
с CUDA под драйвер вашей машины. Проверенная здесь комбинация: Python 3.12,
Torch 2.10.0+cu128, Transformers **5.3.0**. Для переноса используйте отдельное
окружение, не заменяйте Torch рабочего A1/B/D окружения без необходимости.

```bash
cd mlp-adic
# После публикации новой ветки:
git fetch origin
git switch --track origin/experiment/progressive-padic-kv
# Если локальная ветка уже существует:
# git switch experiment/progressive-padic-kv
# git pull --ff-only origin experiment/progressive-padic-kv
cd padic-kv-codec

# Сначала установите подходящий CUDA PyTorch либо активируйте готовое окружение.
python -m pip install 'transformers==5.3.0' 'numpy>=1.26' 'PyYAML>=6' 'pytest>=8'
python -m pip check
```

Scripts добавляют `src/` сами: editable install не обязателен. Если нужен `ckv`
entry point и уже имеются setuptools>=68/wheel:

```bash
python -m pip install --no-index --no-build-isolation --no-deps -e .
```

Это не скачает отсутствующие зависимости. На offline compute node заранее
перенесите venv/wheels и HF snapshot с сетевого login node. `pip check` сам по себе
ничего не устанавливает. Не отключайте build isolation вместо установки runtime deps.

```bash
export CUDA_VISIBLE_DEVICES=3
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1
export PYTHONHASHSEED=0
```

Физическая GPU 3 становится **логической `cuda:0`**, не `cuda:3`.
Если scheduler уже назначает CUDA mask, не перезаписывайте её без согласования.
CPU-проверка ниже не запускает GPU. CUDA parity проверяется отдельной командой.

## E0 — обязательная приёмка

```bash
CUDA_VISIBLE_DEVICES='' python scripts/verify_math.py --output runs/math.json
# Уже на целевой GPU: те же тесты + bitwise CUDA/CPU/oracle parity.
python scripts/verify_math.py --cuda --output runs/math_cuda.json
```

GPU-серию начинать только при успехе **обеих** проверок. Во всех командах ниже
используется `runs/math_cuda.json`; для CPU smoke можно указать `runs/math.json`.
После изменения Python source/tests/scripts или версии Torch повторить проверку.
Оригинальные приложенные oracle/tests сохранены без изменений в `tests/reference/`.

## Данные — явные документы и splits

Подготовьте собственный JSONL (`data/source.jsonl`) с лицензированными текстами.
Каждая строка имеет `id`, `document`, `text`; необязательный `split` из
`train/calibration/validation/test`. Нужны все четыре непустых split.

```json
{"id":"doc123","document":"doc123","split":"train","text":"A complete source document..."}
```

Без явного split используется стабильный hash документа. Не разделяйте один
документ по split. Cross-split дубликаты отклоняются. Длинные документы здесь
обрезаются до первых T tokens для пилота; RULER prompts **не** обрезаются.

```bash
python scripts/prepare_data.py --input data/source.jsonl --output data/corpus
```

Не использовать tiny synthetic test fixtures как научный корпус. В manifest
сохраняются исходный hash, document/text identifiers, split policy и counts.

## E1 — native KV capture и обучение

Первая команда скачивает только явно выбранную frozen Qwen Base revision
`060db6499f32faf8b98477b0a26969ef7d8b9987` и выполняет пилот двух слоёв на GPU.
Если веса уже перенесены в HF cache, убрать `--allow-download`.

```bash
python scripts/capture_kv.py --config configs/c1_qwen_kv_extract.yaml \
  --certificate runs/math_cuda.json --device cuda:0 --allow-download \
  --output runs/capture512

python scripts/fit_codec.py --config configs/fit_c1.yaml \
  --certificate runs/math_cuda.json --device cuda:0 --output runs/c1_seed0
```

`capture` пишет реальные POST-RoPE K/V и соответствующие Q, проверяет K against
native cache, пишет `distributions.json`. Перегон только train/validation tensors
используется fit; отдельные таблицы layer/K-or-V/KV-head. `C=train_max_norm` — train-only.
Resume: повторить **ту же** fit-команду с `--resume`, тем же output и неизменёнными
данными/config/certificate. Не использовать два writers одного output.

Дополнительные методы, каждый со своим output:

```bash
python scripts/fit_codec.py --config configs/fit_c1.yaml --set codec.kind=c2 \
  --certificate runs/math_cuda.json --device cuda:0 --output runs/c2_seed0
python scripts/fit_codec.py --config configs/fit_c1.yaml --set codec.kind=c0 \
  --certificate runs/math_cuda.json --device cuda:0 --output runs/c0_seed0
python scripts/fit_codec.py --config configs/fit_c1.yaml --set codec.kind=residual_vq \
  --certificate runs/math_cuda.json --device cuda:0 --output runs/rvq_seed0
python scripts/fit_codec.py --config configs/fit_c1.yaml --set codec.kind=pq \
  --certificate runs/math_cuda.json --device cuda:0 --output runs/pq_seed0
for bits in 2 4 8; do
  python scripts/fit_codec.py --config configs/fit_c1.yaml --set codec.kind=uniform${bits} \
    --certificate runs/math_cuda.json --device cuda:0 --output runs/uniform${bits}
done
```

C0 имеет `m=d`, PQ — другой размер codebooks: сравнивать actual bytes, не только
значение k. Uniform использует свой `L=bits`, оценивать с `--set k=null` (полный
уровень), а не общим k=4. Для PQ тоже только полный уровень; lower-bit PQ отдельно
обучается с `--set codec.L=2/4/...`.

Для full-only residual VQ абляции добавить `--set fitting.objective=full`.
Для independent bitrate encoder-control: отдельные artifacts с `codec.L=k`,
не выдавать их за общий E_L. C1/C2/RVQ при одинаковом p,L,m,d parameter-matched.
`--set seed=1/2` и новые directories — ещё две seeds shortlist; не запускать
полный огромный grid до rate–distortion screening. p=3/5 и rho задаются через
`--set codec.p=3 --set codec.rho=0.3333333333333333` (это не равноёмкая p=2 замена).

## E2 — offline fixed-query attention

```bash
for k in 0 1 2 3 4; do
  python scripts/run_offline.py --config configs/c2_attention.yaml --set k=${k} \
    --certificate runs/math_cuda.json --device cuda:0 --output runs/offline_c1_k${k}
done
python scripts/run_offline.py --config configs/c2_attention.yaml \
  --set bank=runs/rvq_seed0 --set k=4 \
  --certificate runs/math_cuda.json --device cuda:0 --output runs/offline_rvq
```

Аналогично C0/C2/PQ/INT, меняя bank; для PQ/INT `--set k=null`.
Отчёт разделяет original reconstruction и decoder tail; K-only/V-only/both,
fixed query assumptions и analytical slack. Это не NLL модели.

## E3 — настоящая teacher-forced NLL

```bash
python scripts/run_nll.py --config configs/c3_nll.yaml \
  --certificate runs/math_cuda.json --device cuda:0 --dry-run --output runs/unused
python scripts/run_nll.py --config configs/c3_nll.yaml \
  --certificate runs/math_cuda.json --device cuda:0 --output runs/nll_c1_k4
python scripts/run_nll.py --config configs/c3_nll.yaml --set bank=null \
  --certificate runs/math_cuda.json --device cuda:0 --output runs/nll_identity
```

Dry-run требует все dependencies/data/weights, но не загружает модель для
вычислений и не обучает. Пропущенные файлы — ошибка, не успешный dry-run.
Для T=2048/4096 менять `--set max_tokens=2048/4096`. Это **максимум**, а не
обещание, что все документы имеют эту длину; фактические token counts сохраняются.
Обучение на T=512 и оценка на длинном контексте — distribution-shift ablation;
для long-context calibration повторить E1 на соответствующем T с новым output.

## E4 — streaming, память и RULER

```bash
python scripts/run_generation.py --config configs/c4_streaming.yaml \
  --certificate runs/math_cuda.json --device cuda:0 --output runs/generation_c1_b1
python scripts/run_generation.py --config configs/c4_streaming.yaml --set batch_size=4 \
  --certificate runs/math_cuda.json --device cuda:0 --output runs/generation_c1_b4
python scripts/run_generation.py --config configs/c4_streaming.yaml --set batch_size=8 \
  --certificate runs/math_cuda.json --device cuda:0 --output runs/generation_c1_b8
python scripts/run_generation.py --config configs/c4_streaming.yaml --set bank=null \
  --certificate runs/math_cuda.json --device cuda:0 --output runs/generation_identity
```

Последний неполный batch сохраняется с фактическим размером. Отдельно измеряются
TTFT, TPOT, decode tokens/s, allocator peak и resident code+codec bytes.
Это медленный unfused PyTorch reference с full-decode scratch, ускорение не обещано.

Для RULER подготовьте задачи **официальным** кодом, зафиксировав его SHA:

```bash
git clone https://github.com/NVIDIA/RULER.git external/RULER
git -C external/RULER switch --detach db43f92ff634bbce1c33d1fb15858aec4bba509a
# Следовать pinned upstream README для генерации tasks и зависимостей scorer.
# Затем указать файл с index/input/outputs/answer_prefix в configs/c4_ruler.yaml:
python scripts/run_ruler.py --config configs/c4_ruler.yaml \
  --certificate runs/math_cuda.json --device cuda:0 --output runs/ruler_c1
python external/RULER/scripts/eval/evaluate.py --help
```

Экспортируется `runs/ruler_c1/<task>.jsonl` с `pred` и исходными targets,
совместимый с официальным JSONL-контрактом. Targets **не** входят в prompt.
Используйте upstream scorer для полного набора retrieval/multi-hop/aggregation,
одинаковые tasks/context/decoding budgets для всех методов. Этот exporter сам
не вычисляет «RULER score», не заменяет весь benchmark одной needle-задачей.

## E5 — calibration-only head allocation

```bash
for method in greedy uniform random; do
  python scripts/allocate_precision.py --config configs/c5_adaptive.yaml --set method=${method} \
    --certificate runs/math_cuda.json --device cuda:0 --output runs/policy_${method}
  python scripts/run_nll.py --config configs/c3_nll.yaml --set k=null \
    --set policy=runs/policy_${method}/policy.json \
    --certificate runs/math_cuda.json --device cuda:0 --output runs/nll_${method}
done
```

`budget_bytes` включает tables + selected-layer payload на reference batch/context
+ реальные uint8 head levels. Не включает model, identity layers и scratch.
Все политики расходуют одинаковое число packed planes в пределах доступного
бюджета (последние неполные bytes могут остаться). Сравнивать их потом на одном
и том же фактическом T/batch. Static policy не адаптируется по test targets.

## Validation -> frozen test и отчёт

После заранее определённого validation shortlist фиксировать каждую оценку:

```bash
PYTHONPATH=src python -m padic_kv.cli freeze --config configs/c3_nll.yaml \
  --output runs/selection_c1_nll_seed0.json
python scripts/run_nll.py --config configs/c3_nll.yaml --set split=test \
  --set selection=runs/selection_c1_nll_seed0.json \
  --certificate runs/math_cuda.json --device cuda:0 --output runs/test_c1_nll_seed0
python scripts/aggregate_results.py runs/test_c1_nll_seed0 \
  --output runs/summary_seed0.json
PYTHONPATH=src python -m padic_kv.cli baseline-status
```

Если для validation менялись `--set`, **те же** overrides передать freeze и test.
Test расходует persistent lock; после аварии не стирать его ради повторного score.
Для final shortlist минимум 3 training seeds и парные document bootstrap.
Все directory artifacts запечатаны SHA256; не редактировать bank/capture/metrics
после seal. Переносить code, corpus, bank и manifests, а не только `codecs.pt`.

## Что не запускать как готовое

```bash
PYTHONPATH=src python -m padic_kv.cli conditional mla
PYTHONPATH=src python -m padic_kv.cli conditional kernels
```

Обе команды намеренно завершаются ошибкой с причиной. Нет true MLA модели и
положительного pretrained Pareto-сигнала для kernel engineering. Сильные named
SOTA baseline пока `not_reproduced`, без их подмены локальными quantizers.
