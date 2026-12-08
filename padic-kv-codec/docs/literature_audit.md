# Аудит первоисточников и реализаций

Проверка 8–9 декабря 2026 г. Ниже — primary papers/author repositories;
популярные обзоры и community-клоны не считаются воспроизведением автора.
Фиксация SHA — источник для последующей reproduction, **не** признак, что
upstream был запущен. Числа качества/ускорения статей не переносятся на этот код.
Машинные сведения: [source_audit.json](source_audit.json), executable statuses:
`PYTHONPATH=src python -m padic_kv.cli baseline-status`.

## Математические источники

[Anashin–Khrennikov–Yurova, arXiv:1111.3093v2](https://arxiv.org/html/1111.3093v2)
используется для терминологии совместимости и van der Put representation.
Это не источник предложенного real decoder и не утверждение о KV reconstruction.
Не удалось однозначно идентифицировать указанное в ТЗ название книги
«The p-adic Ergodic Theory and Applications» как точную библиографическую запись;
вместо выдуманного издания фиксируется доступная авторская статья с разделами
по Mahler/van der Put и 1-Lipschitz. Доказательства конкретных конечных bounds
приведены отдельно в [mathematics.md](mathematics.md).

## Квантование и inference

| Источник | Существенное отличие от нашего пилота | Reproduction |
|---|---|---|
| [KIVI, ICML 2024](https://proceedings.mlr.press/v235/liu24bz.html) | Асимметрия K-per-channel/V-per-token; локальный uniform у нас per-token для обоих | Не воспроизведён; upstream Llama/Mistral kernels/API требуют проверки |
| [KVQuant, arXiv v6 / NeurIPS 2024](https://arxiv.org/abs/2401.18079v6) | Pre-RoPE K, non-uniform datatypes, sparse outliers; наш пилот POST-RoPE | Не воспроизведён; deployment с vendored Transformers |
| [Kumar, residual VQ, 2024](https://proceedings.mlr.press/v262/kumar24a.html) | Ближайший prior art для стадийного кодирования | Наш RVQ — local hard assignment baseline, не перенос EMA/scaling автора |
| [CommVQ, ICML 2025](https://proceedings.mlr.press/v267/li25du.html) | RoPE-commuting additive codebook; это не modular/prefix commutation | Не воспроизведён; custom Llama deployment |
| [TurboQuant, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/5c802ef38ab6e366c2ea06eee554c088-Abstract-Conference.html), [arXiv v1](https://arxiv.org/html/2504.19874v1) | Random rotations/scalar quantizers, отдельная inner-product correction | Не воспроизведён; author-verified compatible code не зафиксирован |
| [PM-KVQ, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/afb8caec018d3c8f6ef8b81fa52386fe-Abstract-Conference.html) | Progressive bit-width lowering, block allocation, positional calibration | Не воспроизведён; официальный repo **имеет** Qwen2 KIVI path, но runtime/kernel parity не проверены |
| [GSRQ, ICML 2026](https://proceedings.mlr.press/v306/kim26bf.html) | Gain-shape и weighted residual learning — прямой prior art | Не воспроизведён; не называть наш RVQ «GSRQ» |
| [PatternKV, ICML 2026](https://proceedings.mlr.press/v306/zhang26ci.html) | Pattern alignment перед residual quantization | Не воспроизведён; совпадение слова residual недостаточно |
| [DeepSeek-V2, arXiv v5](https://arxiv.org/html/2405.04434v5) | MLA с compressed joint KV latent и отдельной positional RoPE веткой | E6 blocked; Qwen не заменяет MLA |
| [NVIDIA/RULER](https://github.com/NVIDIA/RULER/tree/db43f92ff634bbce1c33d1fb15858aec4bba509a) | Официальные generation/scoring tasks, не один NIAH | JSONL exporter написан по pinned contract; upstream benchmark не запускался |

По TurboQuant оригинальный attachment OpenReview сначала был недоступен
(challenge); HTML arXiv v1 и proceedings доступны. АрXiv v1 не выдаётся за
полный аудит финального camera-ready. Несколько найденных community repos
не стали автоматически «официальным TurboQuant».

## Версии и лицензии

Официальные KIVI, KVQuant, CommVQ, PM-KVQ и RULER закреплены полными SHA
в JSON. Выборочно прочитаны source/README и Qwen2 integration PM-KVQ;
у последнего используется старое `past_key_value.key_cache`, поэтому наличие
Qwen в имени файла само по себе не доказывает совместимость с cache layers 5.3.
Наш cache использует **реальную установленную** Transformers 5.3.0 API,
не копирует старые adapters.

KIVI LICENSE подтверждён как MIT; RULER исходник содержит Apache-2.0 notice.
У KVQuant/CommVQ/PM-KVQ GitHub metadata не определила repository-wide license:
это **не** доказательство отсутствия всех лицензий, но требует отдельной проверки
перед переносом кода. Их исходники не vendored. Для Python dependencies/model
weights действуют их собственные лицензии. У Qwen0.5B model metadata Apache-2.0.

Qwen checkpoints закреплены SHA, без `trust_remote_code`. FineWeb-Edu revision
записана только как candidate corpus provenance из предыдущего аудита monorepo;
автоматического скачивания/обработки этого dataset здесь нет. Используется
явно подготовленный документный JSONL с SHA и лицензией его владельца.

## Вывод о новизне

Обычные progressive scalar и residual quantizers тоже имеют естественные
вложенные адреса. Перепись адреса как p-адического кода сама по себе не новая
compression technique. Пилот изолирует пользу **жёстко ограниченных** стадий,
multilevel objective и compact conditioning при известных компромиссах.
Выигрыш над local baselines, даже если появится, ещё не является выигрышем над SOTA.
