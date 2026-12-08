# A1 acceptance status — 2026-12-08

This maps the supplied protocol to runnable implementation, not to a successful
scientific outcome. No H1/H2/H3 result or pretrained-Qwen GPU run is asserted.

|Acceptance requirement|Implementation and verification|Status|
|---|---|---|
|Projector algebra, ranks, least-squares lambda, SPD, p=2/3 and row permutation|math modules, test_tree_projectors/test_band_coefficients/test_spd, verify_math.py|CPU verified; CUDA agreement intentionally skipped|
|AdamW beta=0 reference and optimizer resume|ultra_adamw.py/ultra_sgd.py, 20 FP32 steps at atol=rtol=3e-7; state and true tiny-Qwen resume tests|CPU verified|
|Real model, not just LoRA/synthetic matrices|Qwen Base loader; dense_selected, fixed_A, train_AB; correct 64/128 head layout and actual split-half RoPE|True tiny-Qwen CPU forward/backward verified; full pretrained-model regression prepared for cluster|
|Independent per-example second moments|sample_gradients.py, token-mean NLL per distinct calibration document; streaming band statistics; explicit C comparison|CPU verified|
|Immutable honest data and exact target-token accounting|FineWeb pinned streaming preparation, manifest schema v1, tokenizer/file hashes, disjoint IDs/content hashes, token-weighted accumulation and final masking|CPU fixture tests verified; actual FineWeb scan/tokenization not run|
|Structural controls and negative-result stop|study.py natural/Haar/learned/5 random trees, diagonal/budget-diagonal, head scalar and full C; fit A/evaluate B+validation; independent probes; stability/inter-head diagnostics|Full CPU structural pipeline verified on tiny model; actual Stage 2 report must be produced on cluster|
|Resource-aware pilot/confirmation|nine typed model configs; 78-command non-executing pilot plan; separate optimizer LR ranges; matched tokens and optional wall stop; three confirmation seeds; Stage 0/2 certificates for confirm/10M+|Dry-runs and guards verified; no tuning/confirmation launched|
|Audited strong baselines, no invented replacement|actual torch Muon, exact-checkout SOAP/Shampoo/PoLoRA; narrow serialization-only PoLoRA wrapper|CPU integration tests verified; LoRA-RITE license/resume and undocumented manifold baseline remain explicit limitations|
|Complete artifacts and automated figures/statistics|resolved config/env/hash manifests, JSONL, atomic checkpoints with RNG/cursor/operators, ancestral resume curves, eight log-driven figures, LR selection on validation only, paired seed summaries|CPU tests verified, including nonempty plot fixtures and moved result directories|

## Cluster handoff

Use the four CLI stages and CUDA_VISIBLE_DEVICES=1 commands in README. First
prepare immutable data, then real pretrained FP32/BF16 100-step Stage 0, shared
AdamW checkpoints 0/100/200 and Stage 2. Read the generated stage2_summary.md
before starting a pilot series. Do not equate tree isomorphism with a p-adic
effect or token matching with exact FLOP matching. Budget and LR choices in
example configs are starting hypotheses, not tuned winning settings.

The optional external corpus/downstream lm-eval path is not a completed
integration. Rank/gauge/manifold claims, additional fixed/oracle coefficient
ablations and multi-GPU scheduling need their own validated extensions. These
are disclosed boundaries, not silent stand-ins for the primary experiment.
