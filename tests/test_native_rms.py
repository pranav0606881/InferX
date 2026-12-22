import pytest
import torch

from app.rmsnorm import DLL, native_rms, rms_norm

built = pytest.mark.skipif(not DLL.exists(), reason="Run cpp/build_rms.ps1")


def test_missing_library(tmp_path):
    with pytest.raises(OSError):
        with native_rms(tmp_path / "missing.dll"):
            pytest.fail("Unexpected load")


@built
@pytest.mark.parametrize("shape", [(1, 1, 896), (1, 33, 896), (2, 1, 7), (3,)])
@torch.inference_mode()
def test_parity(shape):
    x = torch.randn(shape)
    w = torch.nn.Parameter(torch.randn(shape[-1]))
    original = x.clone()
    expected = rms_norm(x, w, 1e-6)
    with native_rms():
        actual = rms_norm(x, w, 1e-6)
        torch.testing.assert_close(actual, expected)
        assert actual.data_ptr() != x.data_ptr()
        assert torch.equal(x, original)
        assert not rms_norm(torch.zeros_like(x), w, 1e-6).any()


@built
@torch.inference_mode()
def test_native_error_and_restore():
    x = torch.ones(4)
    with pytest.raises(ValueError, match="native"):
        with native_rms() as fn:
            assert fn(None, None, None, 1, 4, 1e-6) == 1
            rms_norm(x, x, 0)
    assert torch.equal(rms_norm(x, x, 0), x)


@built
def test_fallback():
    w = torch.ones(4, requires_grad=True)
    with native_rms():
        rms_norm(w, w, 0).sum().backward()
        assert w.grad is not None
        with torch.inference_mode():
            for x in (torch.ones(8)[::2], torch.ones(4).double(),
                      torch.ones(0, 4)):
                assert torch.equal(rms_norm(x, w, 0), x)
