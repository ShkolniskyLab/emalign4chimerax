"""The full-FFT translation search must preserve mixed precision and its inputs."""
import importlib.util
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from scipy import fft

path = Path(__file__).resolve().parents[1] / "src" / "register_translations_3d.py"
spec = importlib.util.spec_from_file_location("emalign_translation_test", path)
translation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(translation)


@pytest.mark.parametrize("ref_dtype,query_dtype", [
    (np.float32, np.float64), (np.float64, np.float32), (np.float32, np.float32),
])
def test_phase_correlation_reuses_buffers_without_losing_precision(ref_dtype, query_dtype):
    ref = np.random.default_rng(7).normal(size=(17, 17, 17)).astype(ref_dtype)
    shift = [6, -4, 2]
    query = np.roll(ref, shift, axis=(0, 1, 2)).astype(query_dtype)
    ref.setflags(write=False)
    query.setflags(write=False)

    expected = fft.fftn(ref) * np.conj(fft.fftn(query))
    magnitude = np.abs(expected)
    magnitude[magnitude < 2 * np.finfo(ref_dtype).eps] = 1
    expected = expected / magnitude
    inverse = fft.ifftn

    def check_spectrum(spectrum, **kwargs):
        assert spectrum.dtype == expected.dtype
        np.testing.assert_array_equal(spectrum, expected)
        return inverse(spectrum, **kwargs)

    with patch.object(translation.fft, "ifftn", check_spectrum):
        np.testing.assert_array_equal(translation.register_translations_3d(ref, query), shift)
