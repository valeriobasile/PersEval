"""Keep tests offline while allowing real CPU checkpoint restoration."""
import socket

import pytest


def forbidden(*args, **kwargs):
    raise AssertionError('network/model/dataset loading is forbidden in unit tests')


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    import datasets
    import transformers

    monkeypatch.setattr(socket.socket, 'connect', forbidden)
    monkeypatch.setattr(socket, 'create_connection', forbidden)
    for name in ('HF_HUB_OFFLINE', 'HF_DATASETS_OFFLINE', 'TRANSFORMERS_OFFLINE'):
        monkeypatch.setenv(name, '1')
    monkeypatch.setattr(datasets, 'load_dataset', forbidden)
    monkeypatch.setattr(datasets, 'load_from_disk', forbidden)
    for name in ('AutoTokenizer', 'AutoModelForSequenceClassification',
                 'AutoModelForCausalLM', 'AutoModel'):
        monkeypatch.setattr(getattr(transformers, name), 'from_pretrained', forbidden)
