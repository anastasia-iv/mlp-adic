# Primary-source and implementation audit — 2026-12-01

Exact, machine-readable Git commits, upstream URLs, HF revisions and license
API responses are in [source_audit.json](source_audit.json). `audit_sources.py`
resolves tags/HEAD without executing downloaded optimizer code. Re-running it
is an intentional revision change, not a prerequisite for each experiment.
No upstream optimizer implementation is vendored or rewritten in this project.

|Source|Pinned Git commit|License/API and scope|
|---|---|---|
|[Transformers](https://github.com/huggingface/transformers)|aad13b87ed59f2afcfaebc985f403301887a35fc|v5.3.0, Apache-2.0; installed Qwen2 rotate_half checked|
|[PEFT](https://github.com/huggingface/peft)|e3398fc05c556f64a8e8dc248628bae657107488|v0.18.1, Apache-2.0; exact module regex, A/B shapes tested|
|[Accelerate](https://github.com/huggingface/accelerate)|61ff83394592db1052be9e64ab46beb21d794d69|v1.12.0, Apache-2.0; installed, single-device local loop used|
|[SOAP](https://github.com/nikhilvyas/SOAP)|a1e553530fde97d0e6b307d7c82ac6d38b072340|MIT; official preliminary implementation, CPU update/resume tested|
|[Muon](https://github.com/KellerJordan/Muon)|f98f1cacc0263b04290753e32be8d498c1efc806|MIT; experiments call actual torch.optim.Muon in torch 2.10, not this repo's evolving wrapper|
|[Distributed Shampoo](https://github.com/facebookresearch/optimizers)|2837ffc80e1b50f325821b53bd6d8ac8247dbae1|GitHub SPDX NOASSERTION; LICENSE manually inspected: BSD-style three clauses; Python>=3.12; CPU update/resume tested|
|[LoRA-RITE](https://github.com/gkevinyen5418/LoRA-RITE)|d4186b6fedb39300d23c00ce0334db09719da9fc|root license API 404, no license assumed; PyTorch replica, NOT original JAX benchmark|
|[RiemanianFinetune](https://github.com/Bogachevv/RiemanianFinetune)|2d681f8bcd5ed115d30d9b9efe74ceb3b68dfa17|root license API 404; documentation/API insufficient for a validated adapter; not silently substituted|
|[PoLoRA](https://github.com/nikhilgsh/polora)|c9c6e2b7d6977213b152b80243189f9515080b48|Apache-2.0; train_AB pair interface, CPU update/resume with serialization-only adapter tested|
|[lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)|d6de81643928d653435c431bae19945d41d32520|MIT; audited optional evaluation source, not a replacement for validation, no downstream run claimed|

Qwen model revisions: 0.5B `060db6499f32faf8b98477b0a26969ef7d8b9987`,
1.5B `8faed761d45a263340a0528343f099c05c9a4323`; both Base, Apache-2.0.
[Qwen 0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B),
[Qwen 1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B).
[FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)
`sample-10BT`, revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`, ODC-BY;
retain dataset attribution in redistributed derived artifacts.

## Checked API details, not inferred compatibility

SOAP consumes full real 2D matrices; its defaults differ from Adam defaults.
Muon is restricted here to dense_selected 2D q/k matrices; no hidden norm/bias
or embedding policy, because those parameters are frozen. The availability
and exact installed versions are written into every run.
Distributed Shampoo uses its official single-device default; runtime/API
failures are errors, never a diagonal fallback. Its pinned version has
state_dict serialization hooks; CPU continuation was checked.

LoRA-RITE requires alternating A,B pairs, explicit betas and its own
clip_unmagnified_grad (external clipping disabled). The reviewed root file
references an undefined p_new on the relative_epsilon=True branch, which the
adapter forbids. Additional Python instance counters/Namespace state make
generic continuation unvalidated: resume fails explicitly and checkpoints are
marked inference/diagnostic-only. A separate config is supplied but defaults
to license_reviewed=false. Absence of an identified license is not permission
to redistribute the implementation; review upstream terms before enabling.
The upstream README explicitly says its experiment setting differs from the
paper. This project does not claim to reproduce the original paper's numbers.

PoLoRA has no weight_decay argument; require weight_decay=0 for matched LoRA
comparisons. It zeroes factor gradients inside step(), so update diagnostics
use pre-step gradient snapshots for ALL optimizers. Upstream pair_state is
outside optimizer.state and standard state_dict omits it. external_state.py
only saves/restores that tensor dictionary, including power-iteration caches;
no update algebra is changed. Fixed_A is not accepted as PoLoRA/LoRA-RITE.
CPU shape/update tests do not establish numerical stability of any external
optimizer on large Qwen or on CUDA.

Checkout validation enforces audited commit and no source changes/untracked
source; generated __pycache__ files alone are ignored. Imported module must
actually come from that checkout. Do not copy a mismatched pip optimizer into
this project or silently claim the external baseline was reproduced.

## Primary papers inspected for scope

The [SOAP ICLR 2025 paper](https://proceedings.iclr.cc/paper_files/paper/2025/hash/e988664070e9591f93fdcf605f7dc623-Abstract-Conference.html)
motivates a strong matrix-aware comparison; its reported gains are not results
of this project. The [LoRA-RITE ICLR 2025 paper](https://proceedings.iclr.cc/paper_files/paper/2025/hash/bcbc0f660d2dde42f9d1d0ecb14a6f9a-Abstract-Conference.html)
motivates testing factor reparameterizations, not asserting invariance of our
factor Adam updates. [PoLoRA](https://arxiv.org/abs/2607.17620) is a product-aware
LoRA baseline; we use its actual released pair interface.

[Fantastic Pretraining Optimizers](https://arxiv.org/abs/2509.02046) motivates
equal tuning budgets and final-budget reporting rather than intermediate
checkpoint cherry-picking. [SOAP, Muon, and Beyond](https://arxiv.org/abs/2607.20548)
motivates recording update magnitude as well as tokens/wall-clock. These
motivations are our protocol choices, not a transferred performance guarantee.

[DeepMind padic-ml](https://github.com/google-deepmind/padic-ml) is a contrast,
not an implementation dependency or the source of the real-valued optimizer.
Anashin's referenced PDF was not attached to this request and was not reviewed;
no theorem or optimizer attribution to it is made. Our projector/least-squares
claims are explicitly proved and numerically checked in math_notes.md/tests.
