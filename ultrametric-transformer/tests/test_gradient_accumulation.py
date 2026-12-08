import torch
from conftest import tiny_model
from ultraopt.train.evaluate import nll_sum
from ultraopt.data.packing import loss_tokens, take_batch, stream_indices


def test_token_weighted_accumulation_and_final_mask():
    model = tiny_model()
    batch = {"input_ids": torch.tensor([[1, 3, 5, 7], [2, 4, 0, 0]]),
             "attention_mask": torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]]),
             "labels": torch.tensor([[1, 3, 5, 7], [2, 4, -100, -100]])}
    (nll_sum(model, batch)/4).backward()
    full = [p.grad.clone() for p in model.parameters() if p.grad is not None]
    model.zero_grad(set_to_none=True)
    for i in range(2):
        (nll_sum(model, take_batch(batch, [i], "cpu"))/4).backward()
    for a, b in zip(full, [p.grad for p in model.parameters() if p.grad is not None]):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
    assert loss_tokens(take_batch(batch, [0, 1], "cpu", max_tokens=2)) == 2


def test_seeded_data_order_and_cursor():
    full = stream_indices(0, 35, 16, 71, {})
    split = stream_indices(0, 13, 16, 71, {})+stream_indices(13, 22, 16, 71, {})
    assert full == split and sorted(full[:16]) == list(range(16))
    assert full != stream_indices(0, 35, 16, 72, {})
