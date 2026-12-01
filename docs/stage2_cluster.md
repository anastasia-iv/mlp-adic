# Этап II: подготовленный код, не GPU-результаты

Baseline: `cbd97cde33499c8277b768261625709f5dac72fc`, отдельная ветка
`experiment/native-padic-stage2`. Старые эксперименты и их результаты не изменены.
Новый код находится в `src/padic_nn/phase2/`. Локальные проверки выполняются с
`CUDA_VISIBLE_DEVICES=""`. Ни throughput A100, ни CUDA correctness пока не измерены.

Проверка незавершённой сессии 2026-12-01: исправлены frozen-digit guard в
Jacobian lift, учёт validation/report forwards, сравнение real sequence controls
с размером M2 (не случайно последней M3), изоляция allocation protocols в
парной статистике и проверки конфигов до GPU. INT8 kernel читает действительно
упакованные signed-byte tensors; время упаковки включено в G0 timings.

## Перенос и первый запуск

Перенесите репозиторий целиком либо новые коммиты поверх baseline. Рабочий каталог
для команд ниже — корень репозитория. Нужны Python 3.10+, CUDA-сборка PyTorch,
совместимая с драйвером кластера, Triton, PyYAML; для графиков — matplotlib,
для utilization — доступная NVML (иначе поле будет `null`). Локально использованы
Python 3.12.3, torch 2.10.0+cu128, Triton 3.6.0, PyYAML 6.0.3. Это не универсальный
CUDA lockfile: устанавливайте PyTorch под драйвер кластера; G0 фиксирует фактические
версии, GPU UUID и driver. Triton ставится вместе с соответствующим Linux torch
либо как совместимая ему зависимость. Никакие JAX/Julia пакеты не нужны.

```bash
python -m pip install -e '.[stage2,plots]'
CUDA_VISIBLE_DEVICES="" python scripts/run_math_tests.py

# Только CPU smoke, не научное подтверждение и не GPU certificate.
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python scripts/run_stage2.py \
  --config configs/stage2/cpu_smoke.yaml --device cpu --cpu-smoke
CUDA_VISIBLE_DEVICES="" TRITON_CACHE_DIR=/tmp/padic-triton-offline \
  python scripts/compile_stage2_kernel.py

# Просмотр конфигурации: не инициализирует GPU, не создаёт run.
bash scripts/cluster_stage2.sh configs/stage2/g0.yaml --dry-run

# На КЛАСТЕРЕ, когда будет разрешён запуск: сначала только correctness.
CUDA_VISIBLE_DEVICES=1 bash scripts/cluster_stage2.sh configs/stage2/g0.yaml
```

Launcher по умолчанию устанавливает `CUDA_VISIBLE_DEVICES=1`. Внутри процесса
физическая карта 1 имеет логический адрес **`cuda:0`**, не `cuda:1`. Уже заданное
значение переменной не заменяется (важно для scheduler/SLURM). Если scheduler сам
выдаёт изолированную карту, соблюдайте его назначение. Launcher не вызывает sbatch
и не выбирает ресурсы/аккаунт за пользователя.

Успешный G0 выводит каталог `results/stage2/<experiment_id>` с `certificate.json`.
CPU smoke certificate НЕ разрешает GPU-тренинг. Для следующих команд подставьте
реальный путь; это примеры будущего запуска, не уже полученные результаты:

```bash
CUDA_VISIBLE_DEVICES=1 bash scripts/cluster_stage2.sh configs/stage2/g0.yaml --benchmark
CUDA_VISIBLE_DEVICES=1 bash scripts/cluster_stage2.sh configs/stage2/g1_small.yaml \
  --certificate results/stage2/G0_RUN_ID/certificate.json
```

При несовпадении bigint oracle запуск падает; passing certificate не выдаётся.
Изменение исходников, устройства, драйвера/пакетов требует нового G0. Для q>256
используйте `backend: safe` в копии YAML и отдельный сертификат этого backend.
`g0_a100_grid.yaml` — **последующая**, вручную разрешаемая systems-сетка из ТЗ;
сама по себе никогда не запускается. `g0.yaml --benchmark` — небольшой первый probe.

## Что подготовлено

| Этап | Конфигурация | Содержание |
| --- | --- | --- |
| G0 | `g0.yaml` | Signed INT8 dot/INT32 + safe INT64, bigint parity, граничные K, композиции M2/M3; opt-in benchmark |
| G1 | `g1_small.yaml` | Два размера M2, M3 и polynomial teachers; M0/M1, parameter-matched polynomial, real MLP и low-bit STE; random/near-teacher |
| G2 | `g2_equal_forwards.yaml`, `g2_equal_wall.yaml` | Одна M2 и общий teacher/data/init, меняется только optimizer |
| G3 | `g3_transfer.yaml` | Scratch, frozen zero/random lift, lower-digit reoptimization, independent levels; общий суммарный forward-бюджет |
| G4 | `g4_sequence.yaml` | Bilinear/nonlinear recurrence, длины 16/64/256, M0–M3, real GRU/MLP, low-bit, exact algebraic oracle |
| G5 | `g5_iris.yaml` | p=2/3/5, train-only encoder, все 6 class-code permutations на validation, digit-reversal control |

G1 содержит **явный короткий список**, не декартово произведение. Сначала можно
оставить одну case в копии YAML; не удалять неудачные seeds после получения
результатов. `stratum: uniform/sparse`, `noise: 0..1` задаются до обучения.
Для продолжения менять по одной оси: p=2 L=2/4/8; p=3 L=2/3/5;
input_width=2/4/8, width=16/32/64, depth=2/4. Проверять размер конечного пространства:
число train+validation+test не может превышать `q**input_width`. Код откажется
создавать невозможные непересекающиеся выборки. Это особенно важно для p=2,L=2.
Порог G1 — минимум два p=2,L=4 случая с >=90% held-out exact на каждом из >=5
random-init seeds; это консервативное preregistered бюджетное правило, не теорема.
Near-teacher не засчитывается как подтверждение глобального поиска.

Порядок вручную: G0 → G1 small → разбор отрицательных результатов → G2 → G3/G4.
Если G1 не проходит, улучшать поиск, не переходить к миллиону параметров.
Не запускать весь список команд/конфигов автоматической цепочкой.

G5 дополнительно требует `--gate-evidence path.json` вида
`{"G1":["..."],"G2":["..."],"G3":["..."],"G4":["..."]}`: проверяются
checksums завершённых GPU runs, этапы и G1 learnability threshold. G3/G4 должны
быть завершены и проанализированы, не считаются положительными автоматически.
**Qwen/LLM не реализован и не запускается**: нет требуемых научных оснований,
включая более естественный sequence signal и strong baselines.

## Математический контракт

Работа ведётся над `Z/p^L Z`, а не с полными элементами Q_p. M0 — affine,
M1 — square MLP, M2 — polynomial bilinear residual blocks с layout пилота.
M3 — **ограниченная triangular digit-polynomial** модель: выходной разряд k
использует только входные разряды 0..k, константу, все линейные digit terms и
первые `width` квадратичных мономов в фиксированном порядке. Это не полная
табличная M3 и не утверждение универсальности её заданного размера.
У polynomial baseline `width` — число коэффициентов последовательных мономов
по степени; для M2 width=16/depth=2/input=2 это 2209, столько же параметров.
Высокая степень/неидентифицируемость polynomial baseline и различная стоимость
входных признаков фиксируются как ограничения, а не скрываются за числом весов.

Для каждого split до обучения записываются C_k, U_k, prefix frequencies,
collision pairs и majority fraction. Внутри одного input-prefix класса все
совместимые предсказания должны иметь один target prefix, поэтому число верных
кодов ограничено максимальной частотой target prefix. Суммирование даёт U_k.
Однако выбор моды каждого класса независимо может нарушить совместимость
с предками дерева, поэтому U_k **не обязательно достижима** даже на одном k.
Например, p=2,L=2, данные (0→0,2→1): U_1=1/2, U_2=1, но полный перебор всех
64 совместимых таблиц даёт max Acc_2=1/2. Есть и тест tight bound для x→x².
U_k не ограничивает accuracy после произвольного неинъективного real decoder.

Точные остатки считаются отдельно от конечных v_p=0..L-1. Нормированная ошибка —
среднее максимума по выходным координатам `p**(-v_p(error))`, с нормой 0 при
точном равенстве; максимальная возможная норма равна 1. ExactAcc — совместное
равенство всех выходных координат. Native objective: среднее Mismatch_k.
Failure labels требуют свидетельства: observed conflicts → unrealizable;
доказанное expressivity obstruction → unexpressed; совпадающий noiseless
teacher/student → not_found при неудаче. Иначе `undetermined`, а не диагноз
о невозможности обучения. M0/M1 — потенциальные negative controls, но не всякий
случай для них непредставим; универсальный автоматический obstruction не заявлен.

### Переполнение

Для q<=256 centered representatives лежат в
`[-floor(q/2), floor((q-1)/2)]`. Они эквивалентны исходным вычетам; при q=256
получаем [-128,127]. Перед каждым Triton GEMM проверяется
`K * floor(q/2)**2 <= 2**31-1`. Padding нулевой. Bias не добавляется в этот
аккумулятор: dot сначала расширяется до INT64, приводится к [0,q), затем
складывается с canonical bias в INT64 и снова редуцируется.

Safe backend поддерживает `2 <= q <= 2**31`. Canonical multiplication ограничено
`(q-1)**2 < 2**63`, addition — `2*(q-1)`. Reduction chunks выбираются так,
чтобы `chunk*(q-1)**2 + (q-1) <= 2**63-1`. Каждый chunk редуцируется перед
следующим сложением. На CPU разрешён INT64 bmm только если весь dot удовлетворяет
границе; на CUDA используется bounded broadcast/reduction, не предполагается
поддержка `torch.matmul(int64)`. Internal API принимает только canonical tensors;
публичная граница нормализует signed integers и отвергает float. После каждого
native affine/product/add выполняется reduction. Перенос float в native backend
запрещён. Safe path — correctness fallback, без обещания высокой скорости.

Triton выбран для контроля dtype/layout/эпилога и batching кандидатов. cuBLAS
INT8 требует конкретных layout/alignment и compute type; прямой binding пока
не нужен. `torch.compile` не доказывает отсутствие integer overflow и не
решает автоматически отсутствие integer CUDA matmul. Ни один из них не
объявляется измеренным ускорением. Источники: [Triton dot API](https://triton-lang.org/main/python-api/generated/triton.language.dot.html),
[NVIDIA cuBLAS integer compute/layout](https://docs.nvidia.com/cuda/cublas/index.html#cublasgemmex).

### Поиск и точность

Coordinate search сохраняет последовательную семантику (batch=1); block search
меняет группу цифр структурного weight/bias блока; population хранит beam лучших
кандидатов и оценивает независимые предложения совместным forward. Равенство
числа forwards не означает равенства wall-clock. `g2_equal_wall.yaml` — отдельный
allocation protocol. Лимит времени проверяется между batches; один batch или
Jacobian/RREF может выйти за него. Ceiling-limited run не считать equal-wall.

Jacobian refinement применяется к целочисленным polynomial equations только
когда уже есть решение mod p^k, k>=1. Тождество
`F(theta+p^k h)=F(theta)+p^k J(theta)h mod p^(k+1)` следует из Taylor expansion:
все члены порядка >=2 кратны p^(2k), а 2k>=k+1. Конечные разности восстанавливают
J mod p; RREF над F_p логирует rank и solvability. Свободные переменные нулевые;
при неприменимости/несовместности явно используется coordinate fallback.
Это не общий Hensel/minimization algorithm. Каждый Jacobian столбец считается
в exact-forward budget; CPU RREF входит в wall-clock. Для M3 метод отвергнут.
Если следующий шаг затронул бы замороженные parameter digits, lift также
отвергается. Равные текущим параметрам предложения логируются отдельно от
действительно принятых изменений (`unchanged_proposals`).
Native loss сначала суммирует integer mismatch counts и делит один раз:
равные рациональные ошибки не создают ложных «улучшений» из-за разного порядка
округления по уровням (отдельный regression test для N=90,L=3).

Native STE имеет точный integer forward objective и real modular-polynomial
residue-MSE surrogate backward. Это не p-adic derivative и не градиент
дискретного prefix loss. Логируются surrogate forwards. Low-bit real control —
симметричные 8-bit веса с real activations/accumulation, **не native**.
Real MLP имеет digit CE и residue-MSE абляции; это не одинаковые функции потерь
с native prefix mismatch, различие остаётся явно помеченным.

В G3 dataset/teacher создаются один раз на максимальной точности, ниже используются
проекции. Поэтому lower-level splits могут иметь общие projected inputs; это
не дубликаты на финальном уровне и не независимая оценка промежуточного обобщения.
Freeze сохраняет младшие **цифры параметров**, random/zero lift добавляет только
верхние. Independent levels и scratch получают тот же суммарный exact budget,
sequential wall budget делится между уровнями. Параметрический prefix invariant
логируется отдельно и не считается успехом H-D4. Train threshold и validation
threshold по всем Acc_k записываются отдельно. Validation monitoring (по умолчанию
каждые 256 exact evaluations, возможен overshoot на один batch/Jacobian) **входит**
в общий exact budget и wall-clock. Логируются train/validation forward counts и
sample-forwards, поскольку размеры splits различны. G3 добавляет цену предыдущих
уровней к cost-to-final-validation-threshold; `null` означает censored/not reached,
а не нулевую стоимость. Test используется только для финального отчёта, не stopping.

G4 использует disjoint starts/full trajectories. State/transition collisions
ожидаемы в конечном кольце и записываются; `disjoint_pairs: true` включает rejection
и отказ при невозможности построения. GRU получает teacher-forced train sequence;
rollout замыкает предсказанное состояние при тех же экзогенных u_t. First-error-time
1-based, `null` означает «нет ошибки до конца», не ошибку на последнем шаге.
Real controls подбирают число параметров к M2 этой case (либо первой модели,
если M2 не указана); фактический count и reference_space сохраняются.

## Артефакты, статистика, ограничения

Каждый run сохраняет config.yaml, manifest (experiment_id, baseline/Git SHA,
source fingerprint, dirty status, версии CUDA build/cuBLAS wheel/PyTorch/Triton,
device properties), exact datasets, teacher weights, initial/best/last параметры,
сырые histories, validation curves/threshold costs, best-vs-last split metrics, attempts/accepted/failed,
update v_p, rank, время и peak VRAM. Проверочные/report forwards указаны отдельно.
При исключении manifest помечается failed, уже сохранённые raw runs остаются.
Полного checkpoint-resume внутри одной длинной оптимизации пока нет; начать
с малых бюджетов. Старый pilot checkpoint формат не смешивается с Phase II.

G0 benchmark отдельно пишет первый вызов including compile, warmup,
synced wall latency, CUDA-stream time (включая scheduling gaps), profiler kernel
sum (без двойного счёта вложенных CPU ops), host/idle estimate, samples/s,
candidate-evals/s, peak allocated VRAM, NVML utilization с оговоркой sampling
window. Float32 control исполняет аналогичный граф **неточно**; INT8 native
Triton path включает modular epilogue, не является отдельным QAT-классификатором.
Кэш Triton влияет на first-call compilation: метрика не обещает cold compile.

```bash
python scripts/report_stage2.py results/stage2/G2_RUN_ID \
  --output results/stage2/G2_summary.json --plots
```

Парные comparisons используют общие case/teacher/data/init seed IDs, raw
differences, seed-level bootstrap и sign-flip test. Holm исправляет все
method×configuration×endpoint p-values данного отчёта. Sign-flip требует
exchangeability/symmetry null; при 5 парах p-values грубые (минимум 2/32),
bootstrap CI нестабилен. Не трактовать отсутствие significance как равенство.
Failed/missing pairs нельзя незаметно отбрасывать. Графики: train ExactAcc vs
forwards/seconds и final held-out exact vs parameters/precision. Пять seeds —
минимум подтверждающего сравнения, не гарантия statistical power.
Готовый report script поддерживает G1/G2 и G3 (reference `scratch`); G4/G5
имеют отдельные raw schemas и не подмешиваются к этим comparisons. Pairing
проверяет SHA teacher/dataset/initial parameters; разные forward/wall budgets,
source versions и smoke/confirmatory runs никогда не объединяются.
У real controls сохраняются initial/last state dictionaries и явно указано
last-iterate selection; это не native best-of-search checkpoint.

G5 выбирает class codes только по validation, затем однократно оценивает test;
real controls тоже ищут все 6 codebooks с теми же per-codebook бюджетами.
Выбор кодировки и суммарная цена поиска не выдаются за бесплатные. Decoder —
fixed nearest canonical class code в обычной вещественной метрике с фиксированным
tie-break; native exact code accuracy и class accuracy/macro-F1 различаются.

## Сверка источников (2026-11-30; GPU API повторно 2026-12-01)

[DeepMind padic-ml](https://github.com/google-deepmind/padic-ml) обозначен авторами
как work in progress/refactoring; его Berkovich/injective-hull primitives не
считаются готовым finite-ring CUDA backend. Код не импортируется и не исполнялся.
[NonArchimedeanMachineLearning.jl](https://github.com/Paul-Lez/NonArchimedeanMachineLearning.jl)
описывает Julia/Oscar polydisc optimizers (greedy/tree search); это источник
сопоставления, не реализованный здесь внешний baseline. Ревизии из аудита
baseline сохранены в `docs/source_audit.json`; повторный pin HEAD не заявляется.

[Evgrafov 2611.20467v1](https://arxiv.org/abs/2611.20467v1) описывает неуспешные
conversion/reconstruction процедуры для regression и проблемы digit reversal;
не является доказательством trainability native networks.
[Mihara 2603.29905v1, §3](https://arxiv.org/html/2603.29905v1#S3) использует
Q_p-valued output coefficients: theorem нельзя напрямую переносить на
integral compatible M1 над Z/p^L Z. Наш M1 mod2 obstruction не противоречит ему.
[OpenReview KPcwE6qwAh](https://openreview.net/pdf?id=KPcwE6qwAh) при проверке
вернул browser challenge; API также недоступен. Содержимое не верифицировано,
ни одно утверждение или алгоритм не основаны на этой ссылке. Внешние численные
результаты/теоремы не подменяют проверок нашего кода.
