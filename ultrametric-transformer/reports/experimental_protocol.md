# A1 preregisterable protocol and operational limits

## Questions, not conclusions

H1: calibration-fitted structure is stable and better than ordinary Haar and
the distribution of >=5 random address trees. H2: a low-parameter row-second-
moment approximation is useful at an acceptable total cost. H3: actual LM
training improves final-budget loss or predeclared time-to-target under matched
token and separately matched resource budgets. None follows from another.
Heads/checkpoints are dependent measurements, not independent seed replicates.

## Sequence and stop rules

Stage 0: inspect nvidia-smi, exact software/CUDA/device, test math, then run
regression.py for REAL pretrained Qwen. It compares 100 uninterrupted steps
against 50 + resume to 100 for both FP32 and BF16; max weight and validation
NLL differences must each be <=1e-6. CPU tiny-model regression is necessary but
not a CUDA certificate. Re-run after device/software/code changes.

Stage 1: pytest and verify_math.py validate the finite-dimensional theory,
explicit m=8/128 matrices, p=3 exact prime-power toy, permutation equivariance,
zero/nonfinite handling, AdamW reference and state restoration. A CUDA
agreement test remains conditional on actually running it with a visible GPU.

Stage 2: one shared baseline AdamW trajectory, predeclared checkpoints
0/100/200; same frozen base, trainable selection and data cache for every
diagnostic condition. Fit tree and lambda on calibration A ONLY. Evaluate
C approximation on disjoint calibration B and independently drawn Gaussian
probes; also evaluate action/C error on validation gradients without fitting
anything to validation. A/B each contain distinct documents, not neighboring
chunks of the same calibration document. Learned-tree stability uses
cophenetic-distance Pearson correlation across A/B halves and checkpoints.
Validation diagnostic sampling also selects distinct documents. Probe seed
101 is a separate private stream; probe count/seed are recorded. Checkpoint
checksums, exact source/data/config identities, requested step and trainable
tensor shapes are checked before any structural measurement. Incomplete cache
manifests and token-count inconsistencies fail before training.
Logs include full cross-head second-moment block Frobenius norms separately
from an aligned-channel Gram. Full row/multi-head moments are diagnostic costs,
not the cheap training band's advertised complexity.

The operational gate requires mean learned heldout relative Frobenius error
plus margin 0.01 to be smaller than BOTH Haar and the random-tree mean, plus
mean A/B and temporal distance correlations >=0.5 at >=2 checkpoints.
This fixed heuristic recommends proceeding or stopping; it is NOT a p-value,
proof of ultrametric structure or evidence that natural_rope is special.
The JSON retains every tree/head/checkpoint result so negative/mixed results
cannot be replaced by just the favorable mean. Read stage2_summary.md before
launching large series; a negative gate blocks confirm/10M+.

Stage 3: 0.5B dense_selected, five valid layers 0/6/12/18/23, q_proj only.
Pilot budget 2,097,152 supervised next-token targets per run. SGD and AdamW plus
their Ultra variants and every tree/control; momentum=0 is the clean SGD
proof case. SGD paired controls use wd=0. Adam paired controls share wd=0.01.
Initial LR search has three trials per condition; numerical ranges are
method-specific and saved in config. Extend equally allocated search budgets
if boundary solutions persist; equal trial counts with an inappropriate LR
range are not a fair strong-baseline result. Coefficients and learned trees
refresh every 100 optimizer steps from a reserved, independent source.

Stage 4: repeat structural/environment checks on 1.5B. Selected layers
0/7/14/21/27, q_proj, no padding. Confirmation budget 10,485,760 loss tokens;
seeds 71/72/73 independently permute training documents/chunks, paired across
optimizers. Freeze selected LR and settings BEFORE confirmation. Only then
extend to fixed_A/train_AB and additional q/k blocks with their own checks.

Stage 5: strong baseline comparison in compatible parameterizations.
Dense: actual torch Muon, official SOAP and Distributed Shampoo. train_AB:
PoLoRA and, after license/reproduction review, LoRA-RITE. Unsupported modes,
missing dependencies, API errors and unvalidated continuation fail explicitly.
Do not interpret the absence of an external baseline as a win over it.

## Data, loss, tuning and comparisons

Use the immutable pinned FineWeb-Edu bounded-prefix cache for all methods.
Hash splitting is deterministic; normalized-text hashes and document IDs are
disjoint among optimizer-train/calibration/validation/test. Exact duplicate
checking does NOT establish absence of near-duplicates or Qwen pretraining
overlap. Per-document chunks append EOS and never cross documents. The
unmodeled next-token transitions at chunk starts are explicitly omitted.

The loss is summed causal cross entropy over labels[:,1:] != -100 divided by
the valid-token count for the WHOLE accumulated optimizer step. Short chunks
therefore do not receive the weight of full chunks. Final labels are masked
to stop at the exact token budget, even in a partial accumulation step.
Right-padding is attention-masked and never supervised. Gradient clipping is
shared within a comparison except for a documented optimizer-internal policy.
Weight storage/moments are FP32, optional CUDA forward/backward autocast BF16.

Calibration input tokens, optimizer time, evaluation tokens, wall time and peak
allocated VRAM are logged separately. Frozen model storage is not free just
because few matrices train. Setup/download time is separate; post-setup elapsed
includes calibration, training, eval and checkpoint writing, but excludes final
report/checksum generation. The dense 6*parameters*input-tokens FLOP proxy
deliberately omits attention-quadratic and optimizer operations and is not an
exact FLOP measurement or a basis for a precise equal-compute claim.

Primary runs stop at equal target-token budgets. For a separate approximate
matched-wall-clock study, set wall_budget_seconds identically in compared YAML
configs and keep the schedule/token cap fixed in advance. Stopping occurs at
step boundaries, includes calibration/eval, and records actual elapsed and
wall_budget_overshoot_seconds (final evaluation/checkpoint also takes time).
This is not exact compute matching; disclose overshoot and compare measured
loss-vs-wall curves on the same hardware. Do not mix wall-stop and token-stop
summaries. No throughput/time estimate is fabricated before hardware regression.

Optional target_nll must be selected on a separate baseline pilot and frozen
before confirmation. Metrics report the first sampled validation point below
it, without unearned interpolation. LR selection uses final validation NLL,
never test NLL. Final test is logged but not used by automatic selection.
An untouched test at predeclared final settings is still recommended: running
test on every exploratory configuration can contaminate manual judgment.

Final full-budget validation/test are retained, not only best checkpoint loss.
Final wall-budget-stop evaluations are also logged as final curve points.
Resumed histories include ancestors through the exact saved step, not later
updates from a parent that continued. Keep ancestor run directories/checkpoints
when copying results; plotting verifies the ancestry and supports sibling-path
relocation. Duplicate no-op results from completed checkpoints are forbidden.
Aggregation excludes interrupted/failed runs, refuses duplicate condition/seed,
separates LR settings and immutable source/data hashes, and separates
Python/package/CUDA/GPU environments for timing comparisons. It reports mean/std
and descriptive bootstrap intervals with a small-n warning. Paired sign-flip
comparisons pair by seed (n=3 has very coarse resolution); there is no automatic
significance declaration or multiple-comparison correction. Random-tree seeds
are NOT substituted for independent training seeds.

## Remaining boundaries

No pretrained-Qwen GPU trajectory, FineWeb training run, H1/H2/H3 result,
time-to-target improvement or equal-compute win has been obtained locally.
No WikiText-103 integration/downstream lm-eval execution is claimed. If adding
external corpora, pin revisions, document full document reconstruction and
check hashes against all existing splits before interpreting independence.
No native Q_p arithmetic, Berkovich optimization, Anashin T-function mechanism
or gauge invariance is claimed. More flexible fixed-band/oracle/EMA ablations,
large multi-device training and manifold baselines need separate protocols;
current controls explicitly cover identity, diagonal/budget-diagonal, random,
Haar, learned, natural RoPE, degenerate head scalar and full diagnostic row C.
