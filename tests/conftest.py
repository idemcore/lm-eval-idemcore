import pytest

from fake_idemcore import FakeIdemcore, PUBLIC_JWK


@pytest.fixture
def fake(monkeypatch):
    monkeypatch.setenv("IDEMCORE_API_KEY", "ick_test_key")
    monkeypatch.delenv("IDEMCORE_BASE_URL", raising=False)
    with FakeIdemcore() as f:
        yield f


@pytest.fixture
def keys():
    return [PUBLIC_JWK]
