"""Tiny randomly initialized Qwen: CPU API audit, no downloads or pretrained claims."""

import numpy as np
import pytest
import torch
from b_probe.features.qwen_extractor import extract_batch, selected_layers


class CharacterTokenizer:
    padding_side = 'right'
    def __call__(self,texts,**kwargs):
        length = max(map(len,texts))
        ids, offsets, masks = [], [], []
        for text in texts:
            pad = length-len(text)
            ids.append([ord(c)%60+1 for c in text]+[0]*pad)
            offsets.append([(i,i+1) for i in range(len(text))]+[(0,0)]*pad)
            masks.append([1]*len(text)+[0]*pad)
        return {'input_ids':torch.tensor(ids),'attention_mask':torch.tensor(masks),
                'offset_mapping':torch.tensor(offsets)}


def test_qwen_hidden_states_padding_causality_and_freeze():
    transformers = pytest.importorskip('transformers')
    model = transformers.Qwen2Model(transformers.Qwen2Config(vocab_size=64,hidden_size=16,intermediate_size=32,
                                    num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=1))
    model.requires_grad_(False).eval()
    tok = CharacterTokenizer()
    a = {'text':'ab cd','spans':[(0,2),(3,5)]}
    b = {'text':'ab cd ef','spans':[(0,2),(3,5),(6,8)]}
    alone,_ = extract_batch(model,tok,[a],[0,1,2],'cpu')
    mixed,_ = extract_batch(model,tok,[a,b],[0,1,2],'cpu')
    np.testing.assert_allclose(alone[0],mixed[0],atol=1e-6)
    np.testing.assert_allclose(alone[0],mixed[1][:,:2],atol=1e-6)
    assert all(p.grad is None for p in model.parameters())
    encoded = tok([a['text']])
    with torch.no_grad():
        out = model(encoded['input_ids'],output_hidden_states=True)
    assert len(out.hidden_states) == 3
    torch.testing.assert_close(out.hidden_states[0],model.embed_tokens(encoded['input_ids']))
    torch.testing.assert_close(out.hidden_states[-1],out.last_hidden_state)
    assert selected_layers(24) == [0,4,8,12,16,20,24]


def test_selected_layers_short_architecture():
    assert selected_layers(2) == [0,1,2]
