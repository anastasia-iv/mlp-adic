"""Serialization-only adapter: does not change any upstream PoLoRA update."""
import copy
import torch


def serializable_polora(base):
    class SerializablePolora(base):
        def state_dict(self):
            state = super().state_dict()
            state["polora_pair_state"] = copy.deepcopy(self.pair_state)
            return state

        def load_state_dict(self, state_dict):
            state = copy.deepcopy(state_dict)
            pairs = state.pop("polora_pair_state")
            super().load_state_dict(state)
            if set(pairs) != set(range(len(self.pairs))):
                raise ValueError("PoLoRA checkpoint pair mismatch")
            self.pair_state = {i: {k: v.to(device=self.pairs[i][0].device, dtype=torch.float32)
                                   if isinstance(v, torch.Tensor) else v for k, v in values.items()}
                               for i, values in pairs.items()}
    return SerializablePolora
