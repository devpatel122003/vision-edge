import pytest
from inspect_cpu import auc, fit, fixtures, infer, np, read, splits


def test_pixel(tmp_path):
    fixtures(tmp_path)
    a, b, c = splits(tmp_path)
    assert set(a).isdisjoint(b + c) and set(b).isdisjoint(c)
    model = fit(a, b, None)
    np.savez(tmp_path / "m.npz", **model)
    s, m, _ = infer(c, model, None)
    assert m.shape == (20, 128, 128)
    np.testing.assert_allclose(
        s, infer(c, np.load(tmp_path / "m.npz"), None)[0], atol=1e-6
    )
    assert auc([1], [2]) is None
    c[0].write_bytes(b"invalid")
    with pytest.raises(OSError):
        read(c[0])
    assert model["threshold"] == fit(a, b, None)["threshold"]
