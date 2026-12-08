import torch
from .parameter_groups import select_parameters


def load_model(cfg, device):
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(cfg.model_id, revision=cfg.model_revision,
                                                torch_dtype=torch.float32, trust_remote_code=False,
                                                attn_implementation="eager")
    model.config.use_cache = False
    model, groups, blocks = select_parameters(model, cfg.layers, cfg.projections, cfg.mode,
                                              cfg.rank, cfg.lora_alpha, cfg.seed, cfg.p)
    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to(device)
    return model, groups, blocks


def dry_plan(cfg):
    from transformers import AutoConfig
    from .head_layout import head_layout
    config = AutoConfig.from_pretrained(cfg.model_id, revision=cfg.model_revision, trust_remote_code=False)
    h, f, v, layers = config.hidden_size, config.intermediate_size, config.vocab_size, config.num_hidden_layers
    dim = getattr(config, "head_dim", None) or h//config.num_attention_heads
    q, kv = config.num_attention_heads*dim, config.num_key_value_heads*dim
    full = v*h*(1 if config.tie_word_embeddings else 2)+h+layers*(h*(q+2*kv)+q+2*kv+h*q+3*h*f+2*h)
    count, matrices = 0, []
    for layer in cfg.layers:
        if not 0 <= layer < layers:
            raise ValueError("selected layer outside loaded config")
        for projection in cfg.projections:
            if cfg.mode != "dense_selected" and cfg.rank > h:
                raise ValueError("LoRA rank exceeds input dimension; orthonormal A is impossible")
            out = q if projection == "q_proj" else kv
            head_layout(config, projection, (out, h), cfg.p)
            n = out*h if cfg.mode == "dense_selected" else out*cfg.rank+(cfg.rank*h if cfg.mode == "train_AB" else 0)
            count += n
            matrices.append({"layer": layer, "projection": projection, "shape": [out, h], "head_dim": dim})
    adam_like = cfg.optimizer in {"adamw", "ultra_adamw", "soap"}
    if adam_like:
        state_bytes = 8*count
    elif cfg.optimizer in {"sgd", "ultra_sgd"}:
        state_bytes = 4*count if cfg.momentum else 0
    elif cfg.optimizer in {"muon", "polora"}:
        state_bytes = 4*count  # momentum only; excludes extra PoLoRA row/column states
    else:
        state_bytes = None  # do not invent an Adam-like lower bound for a different algorithm
    return {"model_id": cfg.model_id, "revision": cfg.model_revision, "matrices": matrices,
            "estimated_model_parameters": full, "trainable_parameters": count,
            "FP32_model_storage_bytes": 4*full, "gradient_bytes": 4*count,
            "adam_like_state_bytes_lower_bound": 8*count if adam_like else None,
            "optimizer_state_bytes_lower_bound": state_bytes,
            "checkpoint_trainable_and_optimizer_bytes_lower_bound": 4*count+state_bytes if state_bytes is not None else None,
            "row_operator_storage_bytes_upper_bound_if_full": sum((q if p == 'q_proj' else kv)*dim*8 for _ in cfg.layers for p in cfg.projections),
            "target_loss_tokens": cfg.token_budget, "tokens_per_full_step": cfg.batch_size*cfg.accumulation*(cfg.sequence_length-1),
            "wall_budget_seconds": cfg.wall_budget_seconds,
            "calibration_examples_per_refresh": cfg.calibration_examples//2,
            "calibration_reserved_examples_for_disjoint_A_B": cfg.calibration_examples,
            "time_estimate": None, "warning": "no hardware throughput measured; excludes activation, frozen LoRA A, calibration, row operators and temporary memory; null external-state estimates require actual baseline allocation"}
