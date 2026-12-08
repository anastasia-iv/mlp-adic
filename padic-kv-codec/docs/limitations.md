# Известные ограничения и незакрытые пункты

Это готовый **reference pilot E0–E5**, не законченная публикационная GPU-серия.
Локально проверяются только CPU и маленький случайно инициализированный Qwen.
Pretrained Qwen, CUDA parity, long-context quality, throughput не запускались.

Остаётся вне реализованной части полного ТЗ:

- True MLA E6, оптимизированные/fused Triton kernels E7 (явно gated).
- Воспроизведение named upstream SOTA; подробные статусы в `registry.py`.
- LongBench adapter; RULER предоставляет prediction JSONL, но official scorer
  должен запускаться отдельно, и его качество здесь не измерено.
- Non-prefix hierarchical routing VQ; независимые ordinary PQ/RVQ bitrate
  artifacts доступны, но это не полноценная hierarchical-VQ архитектура.
- Learned neural encoder/distillation/STE, attention-aware training objective;
  сейчас hard residual encoder и multilevel MSE, либо full-only ablation.
- Recent full-precision window, sparse outlier side channel, entropy coding,
  pre-RoPE compression, learned RoPE-aware policy, token-adaptive HF routing.
  Ragged format протестирован отдельно; production policy пока static по head.
- Sliding windows, offload, speculative crop, cache overwrite, partial stream reset,
  произвольные HF GenerationMixin modes, distributed inference. Они не подменяются
  молчаливым native cache. Reorder с дублированием beams поддержан и протестирован,
  сам beam-search алгоритм не реализован (генератор greedy).
- CPU numeric tests не доказывают BF16 error bounds для всех возможных чисел.
  После decoder float32 -> native dtype ошибка может чуть увеличиться; реальные
  NLL/quality измеряются, а не выводятся из ideal-real theorem.
- Все данные capture для данного split сейчас загружаются в RAM; для больших
  corpora потребуется shard streaming. Уровень E1 pilot ограничен документами.
- Пик памяти для eager decode может быть выше native из-за scratch и большого
  числа мелких chunks. Python metadata report — нижняя оценка, не allocator census.
  C3 selected-layer budget исключает identity layers/model/scratch; полный runtime
  отчёт их не скрывает. Это не end-to-end fixed-VRAM allocator.

Ни меньший размер кода, ни истинные prefix-инварианты сами по себе не доказывают
новизну или улучшение LLM. Отрицательный Pareto-результат допустим и должен сохраняться.
