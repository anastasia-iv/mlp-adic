# Локальная приёмка, не результаты GPU-экспериментов

Проверено 9 декабря 2026 г. Полная запись с source hash, окружением и числом
тестов: [reports/cpu_acceptance.json](../reports/cpu_acceptance.json).
Certificate записан до commit (поэтому `git_commit` в нём — базовый `059f03d`);
точная идентичность проверенного нового кода задаётся отдельным `source_hash`.

| Проверка | Реальный результат |
|---|---|
| C-KV полный CPU acceptance | **97 passed, 3 skipped**; skipped только CUDA parity для p=2,3,5 |
| Оригинальные приложения отдельно, `unittest discover -s tests/reference -v` | **10 passed**; также входят в 97 выше, не прибавлять повторно |
| SHA256 двух приложенных oracle files | Совпадают с пользовательскими оригиналами |
| Ruff F/E9 и formatter | Pass; original reference файлы не форматировались |
| Offline wheel build, no build isolation/dependency downloads | Pass; experiment CLI всё равно требует source checkout/editable, не standalone wheel |
| Регрессия прежнего корневого D | 50 passed, 2 skipped (CUDA/Sage недоступны) |
| Регрессия B-Probe | 85 passed |
| Регрессия A1 | 59 passed, 5 skipped (optional upstream baselines/CUDA) |

Вначале A1 имел 3 errors из-за отсутствовавших `peft/accelerate`; после
добавления **во временный тестовый каталог** закреплённых A1 зависимостей
`peft==0.18.1`, `accelerate==1.12.0` полный повтор прошёл. Код A1 не менялся.
Рабочее окружение пользователя не переустанавливалось.

Окружение: Python 3.12.3, Torch 2.10.0+cu128 (тесты **CPU**, CUDA mask пустая),
Transformers 5.3.0, NumPy 2.4.3, PyYAML 6.0.3, pytest 9.2.0.

## Что реально проверено

Точное packing сравнивается с independent bigint oracle, включая p=3,5,
L=2/4/8, byte boundaries, m=65, k=0, prefix downgrade и backing-storage size.
Проверены конечная ультраметрика, projection tower, все tiny prefixes C1/C2,
global stage construction, decoder tails/pairwise Hölder, scalar digit order,
gradient check при фиксированных hard assignments и нулевой decoder counterexample.
Attention проверен при fixed query, masked future, K-only/V-only/both и экстремальных
logits; overflow отклоняется явно.

Tiny **random** Qwen: native/identity logits+loss FP32/BF16; POST-RoPE K;
GQA; compressed prefill/incremental parity; future-token invariance; left padding;
duplicate-beam reorder; reset; actual disk checkpoint continuation; отсутствие
full-float shadow для выбранных слоёв; физическое освобождение отброшенных planes;
изолированность precision policy разных requests.

Сквозной pytest smoke вызывает capture -> fit -> sealed bank reload/resume ->
offline attention -> teacher-forced NLL -> batch generation для **C0/C1/C2/RVQ/PQ/INT2**.
Проверяются calibration allocation, применение serialized policy, frozen test choice,
exclusive test lock и RULER JSONL с targets отдельно от prompt. Resume fitting
численно/побитно совпадает с uninterrupted fitting на CPU. Это проверка
исполняемости и API, **не rate–distortion результат реальных pretrained KV**.

## Чего в результатах нет

Нет загрузки pretrained весов Qwen для C-KV, CUDA parity, GPU-seconds, VRAM measurements,
ускорения, long-context NLL, официальных RULER/LongBench scores, выигрыша над SOTA,
true MLA или Triton kernels. Метрики и downstream quality неизвестны до запуска.
Пилот по умолчанию сжимает два слоя, не весь Qwen. E6/E7 намеренно conditional.

Рецепты GPU3 в [README](../README.md) — **будущие команды**, не журнал запусков.
Первый этап на кластере: повторить CPU gate и `verify_math.py --cuda`, затем
E1/E2 против C0/RVQ/PQ/INT4. Не запускать дорогую серию при провале math или
отсутствии полезного Pareto-сигнала.
