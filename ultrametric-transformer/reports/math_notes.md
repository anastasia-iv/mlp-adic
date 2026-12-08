# Mathematics and tested scope

All parameters and gradients are real. Finite p-adic addresses index an ordinary
balanced tree, not Q_p arithmetic. Relabelling Haar projectors is not a discovery.
These proofs are elementary finite-dimensional linear algebra; no claim is
attributed to Anashin or DeepMind. The referenced book PDF was not supplied here.

## Orthogonal resolution

For a bijection a: rows -> {0,...,p^L-1}, P_k averages over equivalence classes
of a_i mod p^k. Each block is the all-ones matrix divided by its block size, so
P_k^T=P_k and P_k²=P_k. Partitions are nested; direct averaging gives
P_j P_k=P_min(j,k). Thus D_0=P_0 and D_k=P_k-P_(k-1) are symmetric mutually
orthogonal projectors, with sum I and ranks 1,p^k-p^(k-1).

For m_k>0, <G,MG>=sum m_k ||D_k G||_F²>0 whenever G!=0.
This establishes a descent direction ONLY for -MG with the current gradient.
A differentiable objective decreases for sufficiently small learning rate.
The quadratic regression test uses eta=1/max(m_k). No Adam, momentum,
weight-decay or nonconvex finite-step convergence guarantee follows.

## What is measured

Each G_s is the gradient of one document chunk's token-MEAN causal NLL.
C=sum G_s G_s^T/(N*d) is PSD and uncentered. It is the column partial trace
of observed-example outer products, with a stated normalization by d.
It is not a centered covariance, a Hessian, an exact Gauss–Newton matrix or
the model-expectation Fisher. A chunk-mean gradient also differs from separate
per-token empirical Fisher terms. Squaring a batch-mean gradient would introduce
cross-example terms; sample_gradients.py explicitly computes separate backwards.

Frobenius inner products satisfy <D_i,D_j>=delta_ij*r_i. Minimizing
||C-sum lambda_k D_k||_F² gives r_k lambda_k=tr(D_k C).
Using D_k²=D_k, tr(D_k G_s G_s^T)=||D_k G_s||_F². This yields exactly
lambda_k=sum_s||D_k G_s||²/(N*d*r_k)>=0, as checked both by explicit C and by
the orthogonality of the least-squares residual to every D_k.

For nonzero C set lambda_bar=tr(C)/m, raw_k=(lambda_k+rho*lambda_bar)^(-alpha),
rho>0 and alpha in {1/2,1}. Divide raw by sum r_k raw_k/m, then use
m_k=(1-beta)+beta*normalized_k, beta in [0,1]. Consequently m_k>0 and tr(M)=m.
Implementation divides lambda by lambda_bar before exponentiation: the removed
global scale cancels in trace normalization, avoiding tiny-energy overflow.
C=0 returns I with a recorded flag. No validation/test coefficient fitting.

## Addresses and model layout

An ordinary leaf ordering is converted to least-significant-digit addresses
by base-p digit reversal. Thus contiguous_haar_tree really has contiguous
ordinary subtrees, not an accidentally even/odd partition. Jointly permuting
rows and their addresses preserves the operator up to conjugation.

The pinned Qwen2 implementation uses split-half rotate_half. For head dimension
m=2^L, natural_rope has leaf order [0,m/2,1,m/2+1,...]. Its finest siblings
are the actual rotation pairs; coarser groups follow contiguous frequency order.
This is a documented inductive bias, NOT evidence of meaningful p-adic geometry.
The installed rotate_half is tested before selecting trainable parameters.
Qwen 0.5B: hidden 896, 14 Q heads, 2 KV heads, head_dim 64, 24 layers.
Qwen 1.5B: hidden 1536, 12 Q heads, 2 KV heads, head_dim 128, 28 layers.
Read dimensions from config; never pad 1536 to 2048. General math supports prime
p with exact m=p^L (including m=9,p=3); this Qwen/RoPE experiment is binary.

Per-head scalar coefficients with per-head trace normalization always yield I.
Hence head_block is a degenerate identity control, not a secretly stronger block
method. A nontrivial cross-head scalar policy would require a separately defined
joint normalization. Unconstrained diagonal uses m numbers; diagonal_budget uses
L+1 fixed contiguous diagonal bins. Full C has m(m+1)/2 numbers, not L+1.

## Updates and LoRA

UltrametricAdamW stores FP32 moments and computes u=m_hat/(sqrt(v_hat)+eps)
BEFORE applying M to u. Decoupled decay multiplies W by 1-lr*wd independently.
At beta=0 the reference is torch.optim.AdamW(fused=False,foreach=False), FP32;
the 20-step CPU test uses atol=rtol=3e-7. The transient device-tree cache is not
serialized; explicit tensor/operator metadata is serialized and rebuilt.
The optional RMS matching preserves ||u|| before decay and is separately logged.

For DeltaW=BA, (BS)(S^-1 A)=BA for invertible S. Elementwise Adam generally
changes its merged update under this reparameterization: a test demonstrates it.
fixed_A uses orthonormal rows (A A^T=I), zero B and freezes A. train_AB is not
gauge-invariant; only B receives the head operator and A uses ordinary updates.
LoRA scaling alpha/r is applied by PEFT, not duplicated in the optimizer.

## Cost and numerical qualifications

Applying projectors and streaming band energies costs O(Lmd). Learned-tree
fitting requires explicit O(m²d) row moments and recursive eigendecompositions;
full inverse gains are O(m³). They are not equated in compute accounting.
Structural diagnostics additionally measure full cross-head moment block norms;
the much cheaper aligned-channel inter-head Gram alone cannot establish
head independence. GPU floating-point reductions can differ from CPU; a separate
CUDA agreement test exists but was not run locally. Deterministic PyTorch mode
is enabled; unsupported deterministic kernels fail rather than silently changing
reproducibility policy.
