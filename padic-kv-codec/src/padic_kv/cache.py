"""Transformers 5.3 Qwen2 cache adapter; receives POST-RoPE K and native GQA heads.

No float shadow for compressed entries. update returns transient decompressed
K/V for eager attention. This saves stored payload, NOT necessarily peak VRAM or
latency: full decode scratch exists and is reported explicitly.
"""

import sys
import torch
import transformers
from transformers.cache_utils import Cache, CacheLayerMixin
from .packing import PackedCodes, tensor_storage_bytes
from .uniform import UniformPacket


def packet_tensors(packet):
    if isinstance(packet, torch.Tensor):
        return [packet]
    if isinstance(packet, UniformPacket):
        return [packet.codes.data, packet.low, packet.step]
    return [packet.data]


def packet_metadata(packet):
    if isinstance(packet, torch.Tensor):
        return 0
    codes = packet.codes if isinstance(packet, UniformPacket) else packet
    return sys.getsizeof(packet) + sys.getsizeof(codes.header)


def join_packets(chunks):
    """Transient byte concatenation, then ONE vectorized decode per head.

    Keep append chunks resident; do not launch an unpack/decoder separately for
    every past token on every read. No full float shadow is introduced.
    """
    uniform = isinstance(chunks[0], UniformPacket)
    codes = [item.codes if uniform else item for item in chunks]
    first = codes[0]
    if any(
        (item.p, item.L, item.m, item.k) != (first.p, first.L, first.m, first.k)
        for item in codes
    ):
        raise ValueError(
            "mixed precision within a head requires a ragged adapter, not this static policy"
        )
    joined = PackedCodes(
        torch.cat([item.data for item in codes], dim=1),
        first.p,
        first.L,
        first.m,
        first.k,
    )
    if uniform:
        return UniformPacket(
            joined,
            torch.cat([item.low for item in chunks], dim=1),
            torch.cat([item.step for item in chunks], dim=1),
        )
    return joined


class CodecBank:
    def __init__(self, codecs=None, levels=None):
        self.codecs = {} if codecs is None else codecs
        self.levels = {} if levels is None else levels
        self.policy_tensors = []

    @staticmethod
    def key(layer, kind, head):
        return f"{layer}:{kind}:{head}"

    def get(self, layer, kind, head):
        key = self.key(layer, kind, head)
        if key not in self.codecs:
            raise ValueError(f"missing selected codec {key}; NO float fallback")
        codec = self.codecs[key]
        return codec, self.levels.get(key, codec.ring.L)

    def to(self, device):
        for codec in self.codecs.values():
            codec.to(device).eval().requires_grad_(False)
        self.policy_tensors = [t.to(device) for t in self.policy_tensors]
        return self

    def tensors(self):
        return [
            t
            for codec in self.codecs.values()
            for t in list(codec.parameters()) + list(codec.buffers())
        ] + self.policy_tensors


class PackedLayer(CacheLayerMixin):
    is_sliding = False
    is_compileable = False

    def __init__(self, index, bank, selected, batch_ids):
        super().__init__()
        self.index, self.bank, self.selected = index, bank, selected
        self.batch_ids = tuple(batch_ids)
        self.length = 0
        self.entries = {"K": [], "V": []}
        self.scratch_lower_bound_bytes = 0

    def lazy_initialization(self, key_states, value_states):
        if (
            key_states.ndim != 4
            or key_states.shape != value_states.shape
            or key_states.shape[0] != len(self.batch_ids)
        ):
            raise ValueError(
                "Qwen KV must have shape [batch,kv_heads,tokens,head_dim] and declared stream IDs"
            )
        if (
            key_states.dtype != value_states.dtype
            or key_states.device != value_states.device
            or key_states.shape[-2] < 1
        ):
            raise ValueError("K/V dtype/device must agree and append must be nonempty")
        self.batch, self.heads, _, self.dim = key_states.shape
        self.dtype, self.device = key_states.dtype, key_states.device
        self.entries = {kind: [[] for _ in range(self.heads)] for kind in ("K", "V")}
        if self.selected:
            for kind in ("K", "V"):
                for head in range(self.heads):
                    codec, k = self.bank.get(self.index, kind, head)
                    if codec.d != self.dim:
                        raise ValueError(
                            "codebook dimension does not match actual model head_dim"
                        )
        self.is_initialized = True

    def get_seq_length(self):
        return self.length

    def get_mask_sizes(self, cache_position):
        return self.length + len(cache_position), 0

    def get_max_cache_shape(self):
        return -1

    @torch.no_grad()
    def update(self, key_states, value_states, cache_kwargs=None):
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        if (
            key_states.shape != value_states.shape
            or key_states.shape[:2] != (self.batch, self.heads)
            or key_states.shape[-1] != self.dim
        ):
            raise ValueError(
                "stream/head/shape mismatch; create a fresh cache for a new batch"
            )
        if (
            key_states.dtype != self.dtype
            or key_states.device != self.device
            or value_states.dtype != self.dtype
            or value_states.device != self.device
        ):
            raise ValueError("dtype/device changed mid-stream")
        positions = (cache_kwargs or {}).get("cache_position")
        expected = torch.arange(
            self.length, self.length + key_states.shape[-2], device=key_states.device
        )
        if positions is not None and not torch.equal(
            positions.to(expected.device), expected
        ):
            raise ValueError(
                "only contiguous append positions supported; no overwrite/mixed documents"
            )
        for kind, states in [("K", key_states), ("V", value_states)]:
            for head in range(self.heads):
                x = states[:, head].contiguous()
                if self.selected:
                    codec, k = self.bank.get(self.index, kind, head)
                    item = codec.encode_pack(x.float(), k)
                else:
                    item = (
                        x.clone()
                    )  # explicit identity control/unselected layer, not fallback
                self.entries[kind][head].append(item)
        self.length += key_states.shape[-2]
        return self.read()

    @torch.no_grad()
    def read(self):
        outputs = []
        for kind in ("K", "V"):
            heads = []
            for head, chunks in enumerate(self.entries[kind]):
                if self.selected:
                    codec, _ = self.bank.get(self.index, kind, head)
                    x = codec.decode_packet(join_packets(chunks)).to(self.dtype)
                else:
                    x = torch.cat(chunks, dim=1)
                heads.append(x)
            outputs.append(torch.stack(heads, dim=1))
        self.scratch_lower_bound_bytes = max(
            self.scratch_lower_bound_bytes,
            sum(t.numel() * t.element_size() for t in outputs),
        )
        return tuple(outputs)

    def reorder_cache(self, beam_idx):
        if self.length:
            self.entries = {
                kind: [
                    [
                        item.index_select(0, beam_idx.to(item.device))
                        if isinstance(item, torch.Tensor)
                        else item.reorder(beam_idx)
                        for item in chunks
                    ]
                    for chunks in heads
                ]
                for kind, heads in self.entries.items()
            }
            self.batch_ids = tuple(self.batch_ids[i] for i in beam_idx.cpu().tolist())
            self.batch = len(self.batch_ids)

    def downgrade(self, k):
        if not self.selected:
            raise ValueError("identity layer has no digit precision")
        # Validate the WHOLE operation before mutating any head/chunk.
        # In particular, a mixed-level policy cannot be partially upgraded.
        if not self.is_initialized:
            raise ValueError("cannot downgrade an empty cache layer")
        for kind, heads in self.entries.items():
            for head, chunks in enumerate(heads):
                codec, current = self.bank.get(self.index, kind, head)
                codec.ring.level(k)
                if (
                    k > current
                    or any(k > item.k for item in chunks)
                    or not getattr(codec, "progressive", True)
                    or isinstance(chunks[0], UniformPacket)
                ):
                    raise ValueError(
                        "downgrade only; non-progressive or erased precision cannot be upgraded"
                    )
        for kind, heads in self.entries.items():
            for head, chunks in enumerate(heads):
                self.entries[kind][head] = [item.prefix(k) for item in chunks]
                self.bank.levels[self.bank.key(self.index, kind, head)] = k

    def reset(self):
        self.length = 0
        self.is_initialized = False
        self.entries = {"K": [], "V": []}
        self.keys = self.values = None

    def offload(self):
        raise ValueError("offloading not validated for this reference packed cache")

    def prefetch(self):
        raise ValueError("offloading not validated")


class PackedCache(Cache):
    def __init__(self, config, bank=None, selected_layers=(), batch_ids=("stream0",)):
        if transformers.__version__ != "5.3.0":
            raise ValueError(
                "cache adapter audited/tested for Transformers 5.3.0; no silent API fallback"
            )
        if config.model_type != "qwen2" or getattr(config, "use_sliding_window", False):
            raise ValueError("only non-sliding Qwen2 GQA supported; NOT MLA")
        if not batch_ids or len(set(batch_ids)) != len(batch_ids):
            raise ValueError("declare distinct initial stream IDs")
        selected = set(selected_layers)
        if any(
            not isinstance(i, int) or not 0 <= i < config.num_hidden_layers
            for i in selected
        ):
            raise ValueError("invalid selected layer")
        # Precision policy is per-cache. Do not let a downgrade in one request
        # change future appends of another request sharing the frozen tables.
        self.bank = (
            CodecBank() if bank is None else CodecBank(bank.codecs, dict(bank.levels))
        )
        if bank is not None:
            self.bank.policy_tensors = bank.policy_tensors
        super().__init__(
            layers=[
                PackedLayer(i, self.bank, i in selected, batch_ids)
                for i in range(config.num_hidden_layers)
            ]
        )

    def bytes_report(self):
        packets = [
            item
            for layer in self.layers
            for heads in layer.entries.values()
            for chunks in heads
            for item in chunks
        ]
        tensors = [t for item in packets for t in packet_tensors(item)]
        payload = tensor_storage_bytes(tensors)
        codebooks = tensor_storage_bytes(self.bank.tensors())
        return {
            "resident_kv_tensor_bytes": payload,
            "shared_codec_tensor_bytes": codebooks,
            "total_cache_and_codec_tensor_bytes": tensor_storage_bytes(
                tensors + self.bank.tensors()
            ),
            "host_packet_metadata_bytes_lower_bound": sum(
                packet_metadata(item) for item in packets
            ),
            "python_container_bytes_lower_bound": sum(
                sys.getsizeof(l.entries) + sys.getsizeof(l.batch_ids)
                for l in self.layers
            ),
            "decode_scratch_lower_bound_bytes": max(
                (l.scratch_lower_bound_bytes for l in self.layers), default=0
            ),
            "has_uncompressed_identity_layers": any(
                not l.selected for l in self.layers
            ),
            "note": "Tensor storage accounting, not CUDA allocator peak. Full decompression scratch is temporary; measure peak VRAM separately.",
        }

    def reset_streams(self, batch_ids=None):
        if batch_ids is not None:
            raise ValueError(
                "partial reset not validated; reset all or create a fresh cache with new stream IDs"
            )
        self.reset()

    def crop(self, max_length):
        raise ValueError("speculative crop not supported by this reference adapter")

    def batch_repeat_interleave(self, repeats):
        if self.layers[0].is_initialized:
            index = torch.arange(
                self.layers[0].batch, device=self.layers[0].device
            ).repeat_interleave(repeats)
            self.reorder_cache(index)

    def batch_select_indices(self, indices):
        self.reorder_cache(indices)
