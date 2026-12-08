# Протокол и приёмка

## Разделение режимов

| Этап | Реализованный код | Что он не доказывает |
|---|---|---|
| E0 | Независимый oracle, exact Torch packing, exhaustive tiny geometry/decoder, attention и tiny random Qwen tests | Не pretrained quality и не CUDA parity без `--cuda` |
| E1 | Frozen Qwen Base native POST-RoPE K/V/Q capture; per-head train-only fitting C0/C1/C2/RVQ/PQ/INT2/4/8 | Нет выполненного pretrained capture |
| E2 | Fixed native Q, causal mask, GQA repetition, K-only/V-only/both, local bounds, reconstruction и actual bytes | Не autoregressive inference |
| E3 | Token-by-token teacher forcing, настоящий compressed cache на каждом шаге, token-weighted NLL/PPL | Нет доказательства NLL из tail bound |
| E4 | Настоящие prefill+greedy decode, batch 1/4/8, padding, timings/VRAM; RULER JSONL exporter | Official benchmark generation/scoring не выполнены |
| E5 | Calibration-only static per-K/V-head greedy/uniform/random, одинаковый selected-layer byte budget, применимая HF policy | Не оптимум и не PM-KVQ; budget не включает identity layers/model/scratch |
| E6 | Явный conditional blocker | Нет true-MLA adapter; Qwen не MLA |
| E7 | Явный conditional gate | Нет Triton/fused kernel, ускорение не заявляется |

## Данные и выбор

JSONL: `id`, `document`, `text`, необязательный `split`. Все строки одного документа
имеют один split. Явные train/calibration/validation/test сохраняются; иначе
document SHA256 deterministically делит 70/10/10/10. Точные whitespace-normalized
дубликаты между split отклоняются. Это не semantic near-dedup: обеспечить её до
`prepare_data.py`, если источник содержит парафразы/near-duplicates. Нельзя
переобозначать официальный test в train. Источник, лицензия и исходный hash
должны быть зафиксированы владельцем корпуса; генератор данных из сети по умолчанию
не запускается. Одна последовательность — один документ, cache между ними новый.

Fitting читает tensors только train и validation: train для статистик/градиента,
validation для выбора лучшего checkpoint. C/rho/архитектуру выбирать на validation;
`C: train_max_norm` использует только train. C3 читает только calibration и
минимизирует средний head-wise reconstruction MSE. Это не oracle по test attention.
Calibration/validation не используются как обучающие примеры codebooks.
В capture есть test для поздней оценки, но fitting его не загружает.

Перед test команда `freeze` запечатывает всю конфигурацию, bank/capture/corpus
fingerprints и policy. Для каждого заранее выбранного метода/seed/типа оценки —
отдельная selection. Test создаёт exclusive `.test.lock` рядом с selection.
Повторный test, в том числе после аварии, требует ручного анализа протокола;
код не удаляет lock. Не создавать новые selection ради подбора по test.

## Идентичность интеграции

Transformers **5.3.0**, Qwen2 non-sliding, eager attention, настоящие GQA dimensions
из config. Cache получает уже повёрнутые K, повторного RoPE нет. Native capture
дополнительно сравнивает вычисленные hook-ом post-RoPE K с настоящим cache.
Отдельные codebooks: layer/K-or-V/KV-head. Query-head -> KV-head через штатный GQA.
Неподдерживаемая версия, отсутствующий codec или несовместимая форма — ошибка,
не fallback к full-precision под видом компрессии.

Пилот по умолчанию сжимает **два слоя**, остальные намеренно identity. Их bytes
включены в cache report. Не выдавать такой пилот за full-model compression.
Для полного режима сначала захватить/обучить все нужные слои, затем NLL/generation.
В каждом update текущие и прошлые K/V реконструируются одинаково: так обеспечивается
prefill/incremental parity одного протокола (а не только quantization past window).
Последний выбранный токен генерации ещё не добавлен в cache; это указано в metrics.

## Сравнения

C1/C2/RVQ с одинаковыми p,L,m,d имеют одинаковое число таблиц и packed byte rate.
RVQ — обычная unconstrained residual/additive quantization, без нормы C*rho^j.
`fitting.objective=full` отключает multilevel loss; для independently trained bitrate
ablation обучать отдельные RVQ artifacts с `codec.L=k`, не называть их одним E_L.
Для строгого parameter-matched сравнения конкретной точки брать и C1 с тем же L=k;
не смешивать это с главным экспериментом truncation одного фиксированного L.
PQ — conventional split-vector nearest-codeword baseline с отдельным codebook
для каждого bitrate; усечение его индекса не имеет смысла и запрещено.
C0 — обязательный ordinary progressive scalar. INT2/4/8 — локальные per-token
affine K/V, **не KIVI**. Равные номинальные биты не означают равные actual bytes:
особенно отличаются PQ codebooks, scalar scales, выравнивание p=3,5.

На каждой кривой учитывать resident tensor bytes + shared tables + отдельно host
metadata, model и actual allocator peak. Никакого подгона «2 bits» без scales.
Сначала screening на validation против RVQ/C0/PQ/INT4, потом shortlist минимум
3 training seeds (0/1/2) и те же документы/queries. Для финальной современной
SOTA-претензии нужны также реальные upstream baselines из registry.

`aggregate_results.py` делает парный codec-reference bootstrap по **независимым
документам**, с token-weighted NLL внутри resample, не по зависимым токенам.
Он не смешивает training seeds в якобы независимые наблюдения. Для отчёта
между seeds отдельно показать все точки и dispersion; CI одного seed не равен CI
рандомизированного training procedure. LongBench scorer и многоуровневая seed×document
статистика не реализованы.

## Время, память и stop rules

Warmup отброшен, CUDA timing с synchronize. End-to-end TTFT/TPOT включает
Python/Torch packing и распаковку. Cache хранит uint8 bytes, не int64 digits.
Codebooks float32. Полные reconstructed K/V существуют временно для eager
attention, не хранятся в cache; report scratch — **нижняя**, не верхняя оценка.
Измерять peak_allocated и peak_reserved; короткий CPU тест ничего не говорит о VRAM.
Host Python containers тоже могут быть велики из-за chunk на каждый append.

E0 certificate связан с Python sources/tests/scripts и Torch version. После
изменений перезапускать. CPU certificate не заменяет тест на целевой CUDA:
для CUDA-run код требует `--cuda` certificate с UUID **той же физической GPU**.
Все тяжёлые команды требуют сертификат; аппарат/конфигурация/хэши/время сохраняются.
Новые output directories обязательны. Fit checkpoint atomic на каждом шаге,
resume привязан к capture/config/source certificate; inference использует validation-best,
resume — last model+optimizer+RNG. Один writer/output. Перенос CPU↔CUDA mid-fit
не заявляется как deterministic resume.

Провал E0 -> stop. Плохой Pareto против RVQ -> не масштабировать без причины.
Потеря NLL/quality -> не заявлять полезность для LLM. Меньше payload, но хуже
throughput -> не заявлять ускорение. MLA и kernel не включаются автоматически.
