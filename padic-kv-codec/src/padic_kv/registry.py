"""Never relabel a local simplified baseline as an upstream reproduction."""

BASELINES = {
    "identity": {
        "status": "implemented",
        "description": "native-dtype identity cache; same frozen Qwen and eager backend",
    },
    "uniform2/4/8": {
        "status": "implemented_local",
        "description": "per-token affine scalar, real bitpacked bytes including FP32 low/step; NOT KIVI",
    },
    "c0": {
        "status": "implemented_local",
        "description": "ordinary progressive scalar; train-only per-channel range",
    },
    "residual_vq": {
        "status": "implemented_local",
        "description": "unconstrained residual/additive tables, same parameters/packing; NOT Kumar/GSRQ reproduction",
    },
    "KIVI": {
        "status": "not_reproduced",
        "sha": "6de8e6e50547f9e240b28b17296affe8a2f034b7",
        "repo": "https://github.com/strategist922/kivi",
        "reason": "upstream Llama/Mistral API/kernel path not validated with this Qwen2 Transformers 5.3 cache",
    },
    "KVQuant": {
        "status": "not_reproduced",
        "sha": "57a238357f0ffe50084670fcd5781c9848f80ea2",
        "repo": "https://github.com/SqueezeAILab/KVQuant",
        "reason": "vendored Transformers/deployment and pre-RoPE sparse-outlier path not ported; license review required",
    },
    "CommVQ": {
        "status": "not_reproduced",
        "sha": "d1f0377429b30ff8933fd0debcbc9c0d4efd06a3",
        "repo": "https://github.com/UMass-Embodied-AGI/CommVQ",
        "reason": "RoPE-commuting vector codebook and custom Llama deployment not ported; license review required",
    },
    "PM-KVQ": {
        "status": "not_reproduced",
        "sha": "c8a2bff80628a3c476c057aa42e13d5e5c55196f",
        "repo": "https://github.com/thu-nics/PM-KVQ",
        "reason": "upstream DOES contain Qwen2 KIVI integration; pinned runtime/kernel/accuracy parity and license not validated here",
    },
    "TurboQuant": {
        "status": "not_reproduced",
        "paper": "https://arxiv.org/abs/2504.19874",
        "reason": "no author-verified compatible implementation pinned; community ports are not automatically official",
    },
    "GSRQ": {
        "status": "not_reproduced",
        "paper": "https://proceedings.mlr.press/v306/kim26bf.html",
        "reason": "gain-shape weighted residual training/deployment not reproduced",
    },
    "PatternKV": {
        "status": "not_reproduced",
        "paper": "https://proceedings.mlr.press/v306/zhang26ci.html",
        "reason": "pattern-alignment residual deployment not reproduced",
    },
    "pq": {
        "status": "implemented_local",
        "description": "ordinary hard-assignment product quantizer; independent codebook per bitrate, full precision only, no bounded-prefix claim",
    },
    "non-prefix hierarchical VQ": {
        "status": "not_implemented",
        "reason": "independent residual-VQ bitrate training available via full objective; a separate hierarchical routing architecture is not implemented",
    },
    "RULER/LongBench": {
        "status": "not_reproduced",
        "repo": "https://github.com/NVIDIA/RULER",
        "sha": "db43f92ff634bbce1c33d1fb15858aec4bba509a",
        "reason": "RULER JSONL real-cache prediction exporter implemented; official generation/scoring must be run separately at pinned revision. LongBench adapter not implemented; no benchmark score claimed",
    },
}


def require_reproduced(name):
    if name not in BASELINES or BASELINES[name]["status"] not in (
        "implemented",
        "implemented_local",
    ):
        raise ValueError(
            f"{name}: not a validated executable baseline; no proxy/fallback allowed"
        )
