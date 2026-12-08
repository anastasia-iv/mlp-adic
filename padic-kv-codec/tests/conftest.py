import torch
import pytest


@pytest.fixture(scope="session", autouse=True)
def cpu_threads():
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)
