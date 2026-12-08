"""Offline fixed-query diagnostics. No claims about global NLL stability."""

from pathlib import Path
import math
import time
import torch
from .artifacts import digest, read_json, write_json, new_run, verify, seal, sha
from .capture import load_capture
from .bank import load_bank
from .attention import attention, attention_bound
from .cache import packet_tensors
from .packing import tensor_storage_bytes


def evaluation_identity(config):
    # Freeze all evaluation choices, not just a nominal bit count.
    return digest(
        {
            "config": {
                k: v for k, v in config.items() if k not in ("split", "selection")
            },
            "bank_checksums": verify(config["bank"]) if config.get("bank") else None,
            "policy_sha256": sha(config["policy"]) if config.get("policy") else None,
            "tasks_sha256": sha(config["tasks"]) if config.get("tasks") else None,
            "corpus_checksums": verify(config["corpus"])
            if config.get("corpus")
            else None,
            "capture_checksums": verify(config["capture"])
            if config.get("capture")
            else None,
        }
    )


def check_split(config):
    split = config.get("split", "validation")
    if split not in ("validation", "test"):
        raise ValueError("evaluation split must be validation or test")
    if split == "test":
        selected = read_json(config["selection"])
        if selected.get("status") != "frozen_before_test" or selected[
            "evaluation_identity"
        ] != evaluation_identity(config):
            raise ValueError("test requires matching frozen pre-test selection")
    return split


def evaluation_run(config, output, certificate, device):
    split = check_split(config)
    directory = new_run(output, config, device, certificate)
    if split == "test":
        # Exclusive, persistent lock. A crashed final test is not permission to
        # rerun until a manual protocol review. Never silently delete this file.
        selection = Path(config["selection"])
        lock = selection.with_suffix(selection.suffix + ".test.lock")
        with lock.open("x") as stream:
            import json

            json.dump(
                {
                    "selection_sha256": sha(selection),
                    "evaluation_identity": evaluation_identity(config),
                    "output": str(Path(output).resolve()),
                    "status": "test_consumed_do_not_remove_without_review",
                },
                stream,
            )
    return directory, split


@torch.no_grad()
def offline(config, output, certificate, device="cpu"):
    output, split = evaluation_run(config, output, certificate, device)
    manifest, samples = load_capture(config["capture"], split)
    bm, bank = load_bank(config["bank"], device, config.get("k"), config.get("policy"))
    if bm["capture_checksums"] != verify(config["capture"]):
        raise ValueError(
            "offline evaluation must use the bank capture and its disjoint held-out split"
        )
    rows = []
    for record, sample in samples:
        for layer in manifest["layers"]:
            native = sample["layers"][str(layer)]
            K, V, Q = (native[k].to(device).float() for k in ("K", "V", "Q"))
            n = K.shape[-2]
            query_positions = (
                torch.linspace(
                    0, n - 1, min(n, config.get("max_queries", 32)), device=device
                )
                .long()
                .unique()
            )
            q = Q[:, :, query_positions].double()
            mask = (
                torch.arange(n, device=device)[None, :] <= query_positions[:, None]
            )[None, None]
            kh, vh = [], []
            reconstruction = []
            packets = []
            for kind, tensor, decoded in [("K", K, kh), ("V", V, vh)]:
                for head in range(manifest["kv_heads"]):
                    codec, k = bank.get(layer, kind, head)
                    x = tensor[:, head]
                    if str(device).startswith("cuda"):
                        torch.cuda.synchronize(device)
                    start = time.perf_counter()
                    payload = codec.encode_pack(x, k)
                    xhat = codec.decode_packet(payload)
                    # Reference encode/decode timings are synchronized, not fused kernels.
                    if str(device).startswith("cuda"):
                        torch.cuda.synchronize(device)
                    elapsed = time.perf_counter() - start
                    decoded.append(xhat)
                    packets.append(payload)
                    error = torch.linalg.vector_norm(x - xhat, dim=-1)
                    item = {
                        "kind": kind,
                        "head": head,
                        "k": k,
                        "mse": float((x - xhat).square().mean()),
                        "relative_l2": float(
                            torch.linalg.vector_norm(x - xhat)
                            / torch.linalg.vector_norm(x).clamp_min(1e-12)
                        ),
                        "cosine_mean": float(
                            torch.nn.functional.cosine_similarity(
                                x, xhat, dim=-1
                            ).mean()
                        ),
                        "max_l2": float(error.max()),
                        "encode_decode_seconds": elapsed,
                        "packet_tensor_storage_bytes": tensor_storage_bytes(
                            packet_tensors(payload)
                        ),
                        "codec_tensor_bytes": codec.bytes_used(),
                    }
                    codes = payload.codes if hasattr(payload, "codes") else payload
                    item.update(
                        packed_bits_per_original_element=8
                        * codes.data.numel()
                        / x.numel(),
                        packed_header_bytes=len(codes.header),
                        original_tensor_bytes=x.numel() * native[kind].element_size(),
                    )
                    if hasattr(codec, "tail_bound") and codec.kind != "residual_vq":
                        z = codec.encode(x)
                        tail = torch.linalg.vector_norm(
                            codec.decode(z, codec.ring.L) - codec.decode(z, k), dim=-1
                        )
                        item.update(
                            decoder_tail_max=float(tail.max()),
                            decoder_tail_bound=codec.tail_bound(k),
                        )
                        item["observed_stage_norm_max"] = [
                            float(
                                torch.linalg.vector_norm(
                                    codec.stage(z, j), dim=-1
                                ).max()
                            )
                            for j in range(codec.ring.L)
                        ]
                        if float(tail.max()) > codec.tail_bound(k) + 1e-5 * max(
                            1.0, codec.C
                        ):
                            raise AssertionError("bounded decoder tail violation")
                    reconstruction.append(item)
            copies = manifest["query_heads"] // manifest["kv_heads"]
            Kd, Vd = (
                K.double().repeat_interleave(copies, 1),
                V.double().repeat_interleave(copies, 1),
            )
            Kh = torch.stack(kh, 1).double().repeat_interleave(copies, 1)
            Vh = torch.stack(vh, 1).double().repeat_interleave(copies, 1)
            reference, weights = attention(q, Kd, Vd, mask)
            for mode, a, b in [
                ("K-only", Kh, Vd),
                ("V-only", Kd, Vh),
                ("both", Kh, Vh),
            ]:
                out, w = attention(q, a, b, mask)
                bound = attention_bound(q, Kd, Vd, a, b, mask)
                err = torch.linalg.vector_norm(out - reference, dim=-1)
                werr = (w - weights).abs().sum(-1)
                if (
                    not (err <= bound["output_bound"] + 1e-9).all()
                    or not (werr <= bound["weights_l1_bound"] + 1e-9).all()
                ):
                    raise AssertionError("fixed-query attention bound failed")
                logit_delta = (
                    (q @ (Kd - a).transpose(-1, -2) / math.sqrt(q.shape[-1]))
                    .abs()
                    .masked_fill(~mask, 0.0)
                )
                top = min(5, n)
                ref_top = weights.topk(top, -1).indices
                test_top = w.topk(top, -1).indices
                # Short causal prefixes have fewer than five valid entries.
                # Do not reward matching arbitrary masked zero-weight tokens.
                valid = torch.broadcast_to(mask, weights.shape).gather(-1, ref_top)
                intersection = (ref_top.unsqueeze(-1) == test_top.unsqueeze(-2)).any(
                    -1
                ) & valid
                overlap = (
                    (intersection.sum(-1) / valid.sum(-1).clamp_min(1)).float().mean()
                )
                rows.append(
                    {
                        "document": record["document"],
                        "id": record["id"],
                        "layer": layer,
                        "mode": mode,
                        "fixed_native_Q": True,
                        "valid_past_only": True,
                        "queries": len(query_positions),
                        "attention_output_l2_mean": float(err.mean()),
                        "attention_output_l2_max": float(err.max()),
                        "weights_l1_max": float(werr.max()),
                        "attention_bound_min_slack": float(
                            (bound["output_bound"] - err).min()
                        ),
                        "attention_bound_max": float(bound["output_bound"].max()),
                        "eps_K_max": float(bound["eps_K"].max()),
                        "eps_V_max": float(bound["eps_V"].max()),
                        "Vmax": float(bound["Vmax"].max()),
                        "max_logit_delta": float(logit_delta.max()),
                        "top5_overlap": float(overlap),
                        "resident_packet_tensor_bytes": tensor_storage_bytes(
                            [t for p in packets for t in packet_tensors(p)]
                        ),
                        "shared_codec_tensor_bytes": tensor_storage_bytes(
                            bank.tensors()
                        ),
                        "reconstruction": reconstruction,
                    }
                )
    write_json(
        output / "metrics.json",
        {
            "status": "completed",
            "experiment": "C-E2",
            "split": split,
            "records": rows,
            "claim_scope": "Offline native fixed-Q diagnostics only; no NLL/speed/MLA claim.",
        },
    )
    seal(output)
    return output
