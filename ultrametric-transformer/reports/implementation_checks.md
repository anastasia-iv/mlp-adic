# Implementation checks — 2026-12-08

Branch: `experiment/ultrametric-transformer-a1`, based on `daddd40`.
Only CPU validation and metadata-only HF config downloads were performed.
No Qwen pretrained weights, FineWeb training data or GPU experiment was run.
No H1/H2/H3 numerical result is claimed by this engineering report.

## Environment actually used

Python 3.12; torch 2.10.0+cu128, transformers 5.3.0, PEFT 0.18.1,
accelerate 1.12.0, datasets 4.5.0, NumPy 2.4.3, PyYAML 6.0.3,
safetensors 0.7.0, HF hub 1.7.1, tokenizers 0.22.2, fsspec 2025.10.0,
pytest 9.0.2. Critical pins: constraints-tested.txt.
During the December 8 local rerun, commands additionally used
`PYTHONPATH=/tmp/mlp-adic-a1-test-deps` for the temporary dependency target and
`MPLCONFIGDIR=/tmp/mlp-adic-a1-mpl` for a writable plotting cache. The normal
cluster virtualenv installation in README needs neither path.
Missing test dependencies were installed into a temporary isolated environment,
not into the repository's existing project environment. Tests used an empty
CUDA_VISIBLE_DEVICES mask. A dependency-resolver attempt to fetch a different
torch/CUDA stack was cancelled; tests used the already-installed torch 2.10.0.

## Commands and outcomes

From ultrametric-transformer, with dependencies available:

```bash
CUDA_VISIBLE_DEVICES='' python -m pytest -q
```

Without optional external checkouts: **59 passed, 5 skipped**. Four skips are
external checkout integrations; one is CUDA agreement, intentionally not run.
With audited SOAP, PoLoRA and Shampoo temporary checkouts:

```bash
CUDA_VISIBLE_DEVICES='' A1_SOAP_REPO=/tmp/mlp-adic-a1-upstream-soap A1_POLORA_REPO=/tmp/mlp-adic-a1-upstream-polora A1_SHAMPOO_REPO=/tmp/mlp-adic-a1-upstream-shampoo python -m pytest -q
```

**63 passed, 1 skipped** (CUDA). These environment paths are local checkouts,
not required hardcoded runtime paths. Each checked commit is in the source audit.
Coverage includes explicit projector algebra at m=8/128, p=3 toy, fitted/streaming
lambda agreement, extreme/zero/nonfinite energies, SPD/descent, row permutation,
RoPE head layout, token accumulation/masking, independent example moments,
gauge ambiguity, disjoint document cache, real tiny-Qwen training/diagnostics,
dense and both LoRA resume modes, checkpoint checksums, seeded data stream,
wall-stop semantics, forbidden confirmation, and validation-only LR selection.
Optional tests exercise genuine upstream updates, including SOAP/Shampoo
continuation and PoLoRA continuation with a serialization-only wrapper.

From repository root, old project regression:

```bash
CUDA_VISIBLE_DEVICES='' python -m pytest -q
```

**50 passed, 2 skipped**. Original native finite-ring source/configs are unchanged.

```bash
python scripts/verify_math.py --device cpu
```

Passed. Maximum absolute streaming-vs-explicit lambda errors:
m=8,p=2: 1.11e-16; m=128,p=2: 2.22e-16; m=9,p=3: 4.44e-16.
The generated math_checks.json contains the current source fingerprint.

All nine Qwen YAML configs loaded under strict validation. Metadata-only
dry_plan calls at pinned HF config revisions returned:

|Configuration|Trainable parameters|
|---|---:|
|0.5B, selected five full q_proj|4,014,080|
|1.5B, selected five full q_proj|11,796,480|
|1.5B, fixed_A rank 16|122,880|
|1.5B, train_AB rank 16|245,760|

FP32 model-storage lower estimates: 1,976,131,072 bytes for 0.5B and
6,174,857,216 bytes for 1.5B; activations/temporary memory are NOT included.
No wall-time or total VRAM prediction was fabricated. dry-run does not execute
the external optimizer or validate its installation: actual instantiation is
covered separately by optional integration tests.

Also checked: compileall for src/scripts, CLI plan generation (78 commands,
no training), metadata environment command, aggregation and eight-figure
rendering with both empty input and nonempty unit-fixture logs. Synthetic
fixture figures are engineering tests, never experimental results.

## Completion audit after the interrupted session

The December 8 continuation rechecked the three baseline checkout commits
without advancing the pinned versions. It closed these implementation gaps:

- Cache schema v1 requires all splits/files, explicit tokenizer fingerprint,
  document cardinalities, tensor shapes/dtypes/padding and exact token counts.
- Structural study validates checkpoint checksum, source/config/data identity,
  step number and trainable tensor schemas before using a checkpoint. Hashes
  stream from disk and are computed once per checkpoint, not per head/tree.
- Heldout diagnostic gradients use distinct validation documents. Probes use
  separately configured seed 101, not the training RNG stream. All statistical
  controls now report both Frobenius and independent-probe action errors.
- Completed resumed runs retain full ancestral curves, including after moving
  sibling run directories. A truncated append at crash EOF is recoverable with
  an explicit warning; complete corrupt log records remain errors.
- Final wall-stop evaluations enter curve logs. Duplicate no-op continuation
  of an already finished budget is refused. Different hardware/runtime versions
  are not pooled in timing statistics.
- Dry-run state storage is optimizer-specific: Muon/PoLoRA are not falsely
  assigned Adam's two-moment lower bound; unknown external state sizes are null.
- Official PoLoRA additionally passed a true tiny-Qwen LM interrupted/resume
  test, not only manually supplied factor-gradient tests.

## Deliberate incompatibilities and unexecuted work

LoRA-RITE root license is not verified; adapter defaults block it pending review.
Its generic state_dict continuation is unvalidated and refused. RiemanianFinetune
has no validated integration. CUDA agreement, pretrained-Qwen 100-step
FP32/BF16 regression, FineWeb streaming/tokenization at scale, structural gates,
pilot tuning, three-seed confirmation and downstream/external-corpus evaluation
must be executed later on the cluster. CPU component-injected unit runs are
marked benchmark_eligible=false and cannot authorize scaling or enter benchmark
aggregation. No synthetic fixture is presented as a pretrained-Qwen run.
