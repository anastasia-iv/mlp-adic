import copy
import pytest
import torch

transformers = pytest.importorskip("transformers")
from transformers import Qwen2Config, Qwen2ForCausalLM
from padic_kv.cache import PackedCache, CodecBank, packet_tensors
from padic_kv.codecs import NestedScalar


def model():
    torch.manual_seed(42)
    config = Qwen2Config(
        vocab_size=51,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        attention_dropout=0.0,
    )
    config._attn_implementation = "eager"
    return Qwen2ForCausalLM(config).eval().requires_grad_(False)


def compressed_cache(m, batch=1):
    bank = CodecBank()
    for layer in range(m.config.num_hidden_layers):
        for kind in ("K", "V"):
            for h in range(m.config.num_key_value_heads):
                c = NestedScalar(2, 4, 8).fit(torch.linspace(-2, 2, 160).reshape(20, 8))
                bank.codecs[bank.key(layer, kind, h)] = c
    return PackedCache(
        m.config, bank.to("cpu"), [0, 1], [f"s{i}" for i in range(batch)]
    )


@torch.no_grad()
def test_identity_logits_and_prefill_incremental_parity():
    m = model()
    tokens = torch.tensor([[2, 3, 4, 5, 6]])
    original = m(tokens, use_cache=True).logits
    cache = PackedCache(m.config)
    actual = m(tokens, past_key_values=cache, use_cache=True).logits
    torch.testing.assert_close(actual, original, atol=1e-6, rtol=1e-5)
    incremental = PackedCache(m.config)
    pieces = [
        m(tokens[:, i : i + 1], past_key_values=incremental, use_cache=True).logits
        for i in range(tokens.shape[1])
    ]
    torch.testing.assert_close(torch.cat(pieces, 1), original, atol=1e-6, rtol=1e-5)


@torch.no_grad()
def test_compressed_prefill_causality_no_float_shadow_and_downgrade():
    m = model()
    x = torch.tensor([[2, 3, 4, 5, 6]])
    cache = compressed_cache(m)
    full = m(x, past_key_values=cache, use_cache=True).logits
    incremental = compressed_cache(m)
    pieces = [
        m(x[:, i : i + 1], past_key_values=incremental, use_cache=True).logits
        for i in range(5)
    ]
    torch.testing.assert_close(full, torch.cat(pieces, 1), atol=2e-6, rtol=2e-5)
    changed = x.clone()
    changed[:, -1] = 33
    other = m(changed, past_key_values=compressed_cache(m), use_cache=True).logits
    torch.testing.assert_close(full[:, :-1], other[:, :-1], atol=1e-6, rtol=1e-5)
    for layer in cache.layers:
        assert layer.keys is None and layer.values is None
        for heads in layer.entries.values():
            for chunks in heads:
                for packet in chunks:
                    assert all(t.dtype == torch.uint8 for t in packet_tensors(packet))
    before = cache.bytes_report()
    for layer in cache.layers:
        layer.downgrade(2)
    after = cache.bytes_report()
    assert after["resident_kv_tensor_bytes"] * 2 == before["resident_kv_tensor_bytes"]
    assert after["decode_scratch_lower_bound_bytes"] > after["resident_kv_tensor_bytes"]
    with pytest.raises(ValueError):
        cache.layers[0].downgrade(3)


@torch.no_grad()
def test_padding_reorder_reset_checkpoint_and_post_rope_semantics():
    m = model()
    x = torch.tensor([[0, 0, 2, 3], [5, 6, 7, 8]])
    mask = torch.tensor([[0, 0, 1, 1], [1, 1, 1, 1]])
    position = (mask.cumsum(-1) - 1).clamp_min(0)
    cache = compressed_cache(m, 2)
    logits = m(
        x,
        attention_mask=mask,
        position_ids=position,
        past_key_values=cache,
        use_cache=True,
    ).logits
    alone = m(
        torch.tensor([[2, 3]]), past_key_values=compressed_cache(m), use_cache=True
    ).logits
    torch.testing.assert_close(logits[0, -2:], alone[0], atol=2e-6, rtol=2e-5)
    before = cache.layers[0].read()[0].clone()
    cache.reorder_cache(torch.tensor([1, 0, 1]))
    torch.testing.assert_close(cache.layers[0].read()[0], before[[1, 0, 1]])
    restored = copy.deepcopy(cache)
    torch.testing.assert_close(restored.layers[0].read()[0], cache.layers[0].read()[0])
    cache.reset_streams()
    assert cache.get_seq_length() == 0
    with pytest.raises(ValueError):
        cache.reset_streams(["s1"])
    # Identity adapter stores exactly the POST-RoPE K returned by native cache.
    reference = m(torch.tensor([[2, 3]]), use_cache=True).past_key_values
    identity = PackedCache(m.config)
    m(torch.tensor([[2, 3]]), past_key_values=identity, use_cache=True)
    torch.testing.assert_close(identity.layers[0].read()[0], reference.layers[0].keys)


@torch.no_grad()
def test_real_checkpoint_continuation_and_policy_isolation(tmp_path):
    m = model()
    cache = compressed_cache(m)
    m(torch.tensor([[2, 3]]), past_key_values=cache, use_cache=True)
    path = tmp_path / "trusted_own_cache.pt"
    torch.save(cache, path)
    restored = torch.load(
        path, weights_only=False
    )  # Only this test's own trusted artifact.
    a = m(torch.tensor([[4]]), past_key_values=cache, use_cache=True).logits
    b = m(torch.tensor([[4]]), past_key_values=restored, use_cache=True).logits
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    sibling = PackedCache(m.config, cache.bank, [0, 1])
    cache.layers[0].downgrade(1)
    assert sibling.bank.get(0, "K", 0)[1] == 4


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.no_grad()
def test_identity_loss_native_dtype(dtype):
    m = model().to(dtype=dtype)
    x = torch.tensor([[2, 3, 4, 5]])
    native = m(x, labels=x, use_cache=True)
    adapted = m(x, labels=x, past_key_values=PackedCache(m.config), use_cache=True)
    torch.testing.assert_close(adapted.logits, native.logits, rtol=0, atol=0)
    torch.testing.assert_close(adapted.loss, native.loss, rtol=0, atol=0)
