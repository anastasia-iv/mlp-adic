# Границы реализации и приёмки

Это подготовленная экспериментальная установка, а не completed paper-grade result.

| Ступень | Готово в коде | Что ещё не получено |
| --- | --- | --- |
| P0 | Independent exact oracle, Fraction sum, exhaustive small axioms/embedding ceiling, FP64 gradcheck, FP32 parity | CUDA numerical/performance validation не выполнялась |
| P1 | Pinned UD/Qwen, exact word offsets/exclusions, frozen layer caches, runtime padding/causal audit | Pretrained 0.5B/1.5B hidden caches не извлечены |
| P2 | Euclidean defect/concentration, single/average linkage, calibration controls | Статистический H0 результат не получен |
| P3 | Expected-MSE digit probe, hard codes, train-only norm, validated checkpoints/test lock | Обучение на настоящих Qwen states не выполнялось |
| P4 | Parameter-matched Euclidean/Poincare/MLP/tree, H&M path/depth, position/type/shuffle/label controls, near/far/depth strata, paired bootstrap/seed tools | Полный 5-seed sweep, complete controlled-stimuli benchmark, sentence-order intervention с повторным LLM extraction не проведены |
| P5 | Qwen1.5B frozen extraction config и тот же probe pipeline | Transfer подтверждение не проведено; нет WordNet/SemCor/BERT/MDL |

Poincare — независимая formula adaptation к cophenetic task, не полная upstream
реплика. У upstream не найдена root license, поэтому его код не копируется и
не исполняется. Parameter matching номинальный; continuous baseline имеет
неограниченную битовую точность и не объявляется bit-matched.

Synthetic teacher строит representable цепочки leafified dependency vertices,
смешанные noisy features и disjoint source IDs. Это smoke оптимизации и pipeline,
не независимое доказательство нового свойства embeddings. Требуемые общие
случайные p-ary деревья проверяются отдельно математическими тестами.

Fixed balanced/contiguous/random controls сейчас доступны на calibration/validation
как zero-fit diagnostics; обязательный matched ordinary-tree control доступен
на test через основной pipeline. Не выдавать calibration diagnostics за test
comparison. `shape_tree` — relabeling того же shape, alias label permutation;
это не второй независимый контроль. Word-order shuffle cached hidden alignment
не заменяет новый forward LLM на переставленном тексте.

Code primary depth cap=4 не измеряет глубокую структуру целиком. Если primary
хороший только из-за clipping/collisions, H1 не подтверждена: нужны distance MSE,
prefix curves, full representability и length/depth strata. Exact optimal
embedding ceiling вычисляется только на малых q^n; для остальных не обещается
невыполнимый глобальный оптимум.

Статистика: document/sentence bootstrap одной seed и dispersion >=5 seeds
реализованы; полноценный hierarchical seed×document CI и energy/NVML integration
не реализованы. `energy_joules=null`, а не оценка по времени. VRAM/wall time
записываются при GPU-запуске. Готовых научных графиков и публикационных таблиц
нет; JSON artifacts сохранены для анализа, plotting остаётся отдельной работой.

Test-lock одноразовый; не удалять его ради переоценки удобного seed. Preregistration
человеческого выбора между runs нельзя гарантировать одними checksum. Selector
не должен использоваться для post-hoc best-layer claims. Все неудачи публикуются.

Stop-0 — падает oracle/gradcheck/tree/alignment audit: не запускать обучение.
Stop-1 — нет преимуществ над matched geometric/position/type controls: H1 не
подтверждена. Ordinary tree равен p-adic коду по определению; требование строгого
превосходства над его изометрической копией бессмысленно. Возможный claim —
декодируемость ограниченной иерархии, не уникальное преимущество p-adic записи.
Stop-2 — нестабильность между seeds/слоями/доменами, архитектурный ceiling или
test leakage: ограничить claim. Ни один результат probe автоматически не
разрешает B-Op или не доказывает p-adic вычисления внутри Qwen.
