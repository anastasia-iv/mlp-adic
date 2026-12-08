from dataclasses import replace
import pytest
from ultraopt.config import Config, load_config


@pytest.mark.parametrize("changes,error", [({"lr": "0.01"}, TypeError), ({"batch_size": True}, TypeError),
    ({"gradient_checkpointing": "false"}, TypeError), ({"rho": 0}, ValueError), ({"tree": "mystery"}, ValueError),
    ({"layers": []}, ValueError), ({"sequence_length": 1}, ValueError)])
def test_strict_config(changes, error):
    with pytest.raises(error):
        replace(Config(model_revision="a"*40, data_revision="b"*40), **changes).validate()


def test_shipped_configs():
    from pathlib import Path
    for path in Path("configs").glob("qwen*.yaml"):
        load_config(path)
    assert replace(Config(model_revision="a"*40, data_revision="b"*40), tree="identity").validate().operator == "identity"
