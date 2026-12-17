"""Signature-matching unit tests on synthetic NDVI curves."""
import numpy as np
import pytest

from forestloss import signatures

T = 36
t = np.arange(T)


def agriculture(shift=0):
    """Kharif + Rabi: two sharp green-ups."""
    return 0.2 + 0.5 * np.exp(-((t - 10 - shift) ** 2) / 6) + 0.45 * np.exp(-((t - 27 - shift) ** 2) / 6)


def barren(_=0):
    """Flat and low all year (small noise added by caller)."""
    return 0.12 + 0.01 * np.sin(2 * np.pi * t / T)


def herbs(shift=0):
    """One broad monsoon flush, then a slow dry-season decline."""
    return 0.15 + 0.4 * np.exp(-((t - 14 - shift) ** 2) / 40)


GENERATORS = {1: agriculture, 2: barren, 3: herbs}


def _samples(fn, n, rng):
    return np.vstack([fn(rng.integers(-1, 2)) + rng.normal(0, 0.02, T) for _ in range(n)])


def test_fill_clouds_interpolates_gaps_and_edges():
    curve = herbs().astype(np.float32)
    gappy = curve.copy()
    gappy[[0, 1, 15, 16, 17]] = np.nan
    filled = signatures.fill_clouds(gappy[None, :], sigma=0)[0]
    assert not np.isnan(filled).any()
    assert filled[0] == pytest.approx(curve[2])            # edge: carried from first valid value
    assert abs(filled[16] - curve[16]) < 0.05              # interior: linear interpolation


def test_fill_clouds_keeps_fully_empty_rows_nan():
    rows = np.vstack([np.full(T, np.nan), herbs()])
    out = signatures.fill_clouds(rows)
    assert np.isnan(out[0]).all() and not np.isnan(out[1]).any()


def test_znormalize_removes_level_and_amplitude():
    a = herbs()
    z = signatures.znormalize(np.vstack([a, 2 * a + 0.3]))
    np.testing.assert_allclose(z[0], z[1], atol=1e-5)      # same shape -> same signature
    np.testing.assert_allclose(z.mean(axis=1), 0, atol=1e-5)


def test_resample_rows_changes_length_only():
    out = signatures.resample_rows(np.vstack([herbs()]), 24)
    assert out.shape == (1, 24)
    assert out[0, 0] == pytest.approx(herbs()[0]) and out[0, -1] == pytest.approx(herbs()[-1])


def test_derive_and_match_recovers_driver_classes():
    rng = np.random.default_rng(0)
    train = {c: signatures.znormalize(_samples(fn, 200, rng)) for c, fn in GENERATORS.items()}
    centroids, labels, skipped = signatures.derive_signatures(train, k=2, seed=0)
    assert skipped == [] and len(centroids) == 6

    truth = np.repeat([1, 2, 3], 100)
    test = np.vstack([_samples(GENERATORS[c], 100, rng) for c in (1, 2, 3)])
    pred, dist = signatures.nearest_centroid(signatures.znormalize(test), centroids, labels)
    assert (pred[truth != 2] == truth[truth != 2]).mean() > 0.95
    assert (dist >= 0).all()


def test_derive_skips_classes_with_too_few_samples():
    rng = np.random.default_rng(1)
    curves = {1: signatures.znormalize(_samples(agriculture, 50, rng)),
              2: signatures.znormalize(_samples(herbs, 2, rng))}
    _, labels, skipped = signatures.derive_signatures(curves, k=3)
    assert skipped == [2] and set(labels) == {1}


def test_signature_files_round_trip(tmp_path):
    rng = np.random.default_rng(2)
    for code, name in [(1, "1_agri"), (2, "2_barren"), (3, "3_herbs")]:
        np.save(tmp_path / f"{name}.npy", signatures.znormalize(_samples(GENERATORS[code], 4, rng)))
    centroids, labels = signatures.load_signature_dir(str(tmp_path))
    assert centroids.shape == (12, T)
    np.testing.assert_array_equal(np.bincount(labels)[1:], [4, 4, 4])
