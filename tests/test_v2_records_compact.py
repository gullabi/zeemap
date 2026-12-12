"""V2m, V2n: compact records (FWD-16): float32 records summed in float64 (`model.records_dtype`), and a rank-k basis in
mu for mu-grid libraries (`model.mu_rank`), on a synthetic mu-grid library whose records have rank 2 in mu."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

import synth
from zeemap import field
from zeemap.forward import Forward
from zeemap.library import Library, write_info, write_slice
from zeemap.likelihood import Objective
from zeemap.surface import fibonacci

from test_v2_forward_model import cfg, dataset

pytestmark = pytest.mark.tier1

MUS = [0.05, 0.3, 0.6, 1.0]
TH = np.array([[300.0, 50.0, 200.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.6],
               [250.0, -80.0, 120.0, 0.05, 0.0, -0.05, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2]])


@pytest.fixture(scope="module")
def rank2_lib(tmp_path_factory):
    """Records (1 - mu) A + mu^2 B with A, B the synthetic variants a and b: rank 2 in mu (to float32 rounding)."""
    d = tmp_path_factory.mktemp("mu_rank2")
    inf = dataclasses.replace(synth.info("a"), mus=np.asarray(MUS), teffs=np.array([30000.0]))
    write_info(d, inf)
    base = dataclasses.replace(inf, mus=np.array([1.0]))
    a, b = synth.make_slice(30000.0, "a", base), synth.make_slice(30000.0, "b", base)
    write_slice(d, inf, 30000.0, np.stack([(1.0 - m) * a + m * m * b for m in MUS]).astype(np.float32))
    return d


def _fw(libdir, **model):
    return Forward(Library(libdir, teffs=[30000.0]), fibonacci(2000), field.get_model("dqo"),
                   dataset(phases=(0.0, 0.4)), cfg(**model))


def _nll_both(fw):
    """-ln L from the spectra and from the node weights (the pre-whitened path): they must agree."""
    ds = fw.dataset
    obj = Objective(ds, {"objective": {"kind": "chi2", "scale": False}})
    assert obj.bind_forward(fw) == "on"
    I, VI, bad = fw.spectra(TH)
    return obj.neg_log_l(I, VI, bad), obj.neg_log_l_nodes(*fw.node_weights_batch(TH)[:3])


def test_v2m_float32_records(rank2_lib):
    """float32 records hold half the bytes, are not factored, and give the float64 spectra to float32 rounding
    (1e-6 relative in I, 1e-9 in V/I); the node-weight path gives the spectra path's -ln L (1e-10)."""
    f64, f32 = _fw(rank2_lib), _fw(rank2_lib, records_dtype="float32")
    assert f32.records.dtype == np.float32 and f32.records.nbytes * 2 == f64.records.nbytes
    assert all(f is None for f in f32.factors)
    I0, V0, _ = f64.spectra(TH)
    I1, V1, _ = f32.spectra(TH)
    ok = np.isfinite(I0)
    np.testing.assert_allclose(I1[ok], I0[ok], rtol=1e-6)
    np.testing.assert_allclose(V1[ok], V0[ok], rtol=0, atol=1e-9)
    a, b = _nll_both(f32)
    np.testing.assert_allclose(b, a, rtol=1e-10)
    with pytest.raises(ValueError, match="records_dtype"):
        _fw(rank2_lib, records_dtype="float16")


def test_v2n_mu_rank(rank2_lib, synth_lib):
    """A rank-2 basis in mu reproduces the spectra of records of rank 2 in mu (to float32 rounding, 1e-6) with 2 of the
    4 mu planes; rank 1 does not (above 1e-3); the node-weight path agrees with the spectra (1e-10); the histograms of
    node_weights still sum over the library's mu values; mu_rank needs a mu-grid library and 1 <= k <= NMU (0 = off); both
    settings are known to the configuration check."""
    full, r2, r1 = _fw(rank2_lib), _fw(rank2_lib, mu_rank=2), _fw(rank2_lib, mu_rank=1)
    assert r2.records.shape[1] * 2 == full.records.shape[1] and r2.mu_basis.shape == (4, 2)
    I0, V0, _ = full.spectra(TH)
    ok = np.isfinite(I0)
    I2, V2, _ = r2.spectra(TH)
    np.testing.assert_allclose(I2[ok], I0[ok], rtol=1e-6)
    np.testing.assert_allclose(V2[ok], V0[ok], rtol=0, atol=1e-8)
    I1, _, _ = r1.spectra(TH)
    assert np.max(np.abs(I1[ok] / I0[ok] - 1.0)) > 1e-3
    a, b = _nll_both(r2)
    np.testing.assert_allclose(b, a, rtol=1e-10)
    np.testing.assert_allclose(r2.node_weights(TH[0]), full.node_weights(TH[0]), rtol=1e-14)
    with pytest.raises(ValueError, match="mu_rank"):
        _fw(rank2_lib, mu_rank=5)
    assert _fw(rank2_lib, mu_rank=0).mu_basis is None  # 0 = off
    from zeemap.config import ConfigError, from_dict
    for k, v in (("records_dtype", "float32"), ("mu_rank", 4)):
        try:
            from_dict({"model": {k: v}}, "v2n")
        except ConfigError as e:
            assert "unknown key" not in str(e), e
    with pytest.raises(ValueError, match="mu_rank"):
        _fw(synth_lib, mu_rank=1)  # mu = 1 library


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_v2o_product_over_weighted_nodes(rank2_lib, dtype, monkeypatch):
    """The product over the weighted nodes only (numba loop, zeemap#17) gives the range product's -ln L (1e-12) on
    unfactored float64 and float32 records, raw and pre-whitened paths, with rank in mu off and on; the loop is taken
    when rows x weighted nodes <= NODE_LOOP_FACTOR x node range."""
    import zeemap.likelihood as lk

    calls = []
    loop = lk.weighted_rows
    monkeypatch.setattr(lk, "weighted_rows", lambda *a: calls.append(1) or loop(*a))
    for rank in (0, 2):
        fw = _fw(rank2_lib, records_dtype=dtype, mu_rank=rank)
        fw.factors = [None] * len(fw.factors)  # the loop serves unfactored records (real libraries, float32)
        obj = Objective(fw.dataset, {"objective": {"kind": "chi2", "scale": False}})
        assert obj.bind_forward(fw) == "on"
        nodes = fw.node_weights_batch(TH)[:3]
        used = np.flatnonzero(np.any(nodes[0] != 0.0, axis=(0, 1)))
        assert used.size < used[-1] - used[0] + 1  # gaps inside the range: the loop skips rows
        out = {}
        for factor in (0.0, 1e9):  # never / always the loop
            monkeypatch.setattr(lk, "NODE_LOOP_FACTOR", factor)
            for mode in ("pre", "raw"):
                monkeypatch.setattr(Objective, "_prefer_pre", staticmethod(lambda *a, m=mode: m == "pre"))
                n0 = len(calls)
                out[factor, mode] = obj.neg_log_l_nodes(*nodes)
                assert (len(calls) > n0) == (factor > 0)
        for mode in ("pre", "raw"):
            np.testing.assert_allclose(out[1e9, mode], out[0.0, mode], rtol=1e-12)
