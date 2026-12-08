import torch
import pytest
from transformers import Qwen2Config, Qwen2ForCausalLM


@pytest.fixture(autouse=True)
def small_cpu_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def tiny_model():
    torch.manual_seed(71)
    return Qwen2ForCausalLM(Qwen2Config(vocab_size=32, hidden_size=16, intermediate_size=32,
                                      num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                                      attention_dropout=0., tie_word_embeddings=True))


class Tokenizer:
    pad_token_id, eos_token_id = 0, 1
    def __call__(self, text, **kwargs):
        return {"input_ids": [2+ord(c)%30 for c in text]}
    def save_pretrained(self, path):
        path.mkdir()
        (path/"tokenizer.json").write_text('{"fixture": true}')
