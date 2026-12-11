"""V2l: memory of the forward model's setup (DESIGN.md section 7), on the synthetic library with 3 mu values."""

from __future__ import annotations

import tracemalloc

import numpy as np
import pytest

import synth
from zeemap import field
from zeemap import forward as fwd
from zeemap.forward import Forward
from zeemap.library import Library
from zeemap.surface import fibonacci

from test_v2_forward_model import cfg, dataset

pytestmark = pytest.mark.tier1


def test_v2l_records_built_without_copies(tmp_path, monkeypatch):
    """Building the records holds no float64 copy of a library slice and no second copy of the records: the peak of
    the record build (numpy allocations; the convolution matrix built beforehand and the factoring left out) stays
    below the records plus the convolution matrix plus half a float64 slice; the slice itself is a memory map, not
    read into the process's own memory."""
    synth.write_library(tmp_path, "a", mus=[0.001, 0.5, 1.0])
    lib = Library(tmp_path, teffs=[30000.0])
    ds, surf, fm = dataset(phases=(0.0, 0.4)), fibonacci(500), field.get_model("dqo")
    monkeypatch.setattr(fwd, "factor_records", lambda R: None)
    T, ok = fwd.convolution_resampling_matrix(lib.info.wavelengths, ds.grid, cfg()["model"]["fwhm"])
    monkeypatch.setattr(fwd, "convolution_resampling_matrix", lambda *a: (T, ok))
    tracemalloc.start()
    try:
        fw = Forward(lib, surf, fm, ds, cfg(ld_mode=3))
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    half_slice64 = lib.info.slice_nbytes()  # float32 bytes = half the float64 slice
    assert peak < fw.records.nbytes + T.nbytes + half_slice64, (peak, fw.records.nbytes, T.nbytes, half_slice64)
    assert isinstance(lib.slice(30000.0).base, np.memmap) or isinstance(lib.slice(30000.0), np.memmap)


def test_v2l_unfactorable_records_skip_the_svd(monkeypatch):
    """A record set that cannot be factored to COMPRESS_TOL (here full rank) is refused from the eigenvalues of its
    Gram matrix, without the SVD; one with decaying singular values is still factored."""
    rng = np.random.default_rng(5)
    n, M = 300, 200
    R = rng.normal(size=(n, 2, M))

    def no_svd(*a, **k):
        raise AssertionError("SVD called")

    with monkeypatch.context() as m:
        m.setattr(np.linalg, "svd", no_svd)
        assert fwd.factor_records(R) is None
    sv = 10.0 ** -np.arange(0, 12, 0.5)
    R = np.stack([(rng.normal(size=(n, sv.size)) * sv) @ rng.normal(size=(sv.size, M)) for _ in range(2)], axis=1)
    assert fwd.factor_records(R) is not None


def test_v2l_wide_records_gram_check_is_small():
    """The Gram check on a wide set (fewer node rows than pixel columns, usual without a mu grid) uses the n x n Gram
    matrix: its peak stays within twice the records' bytes, not the c x c matrix (here 8 x the records)."""
    R = np.random.default_rng(6).normal(size=(300, 2, 2000))
    tracemalloc.start()
    try:
        assert fwd.factor_records(R) is None
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 2 * R.nbytes, (peak, R.nbytes)
