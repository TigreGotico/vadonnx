import numpy as np
import pytest

from vadonnx.audio import read_wav, resample, to_float32_mono


def test_int16_bytes_roundtrip():
    src = np.array([0, 16384, -16384, 32767, -32768], dtype=np.int16)
    out = to_float32_mono(src.tobytes())
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, src.astype(np.float32) / 32768.0, atol=1e-6)


def test_int16_array_and_float_passthrough():
    i16 = np.array([0, 32767, -32768], dtype=np.int16)
    np.testing.assert_allclose(to_float32_mono(i16), [0, 32767 / 32768, -1.0], atol=1e-6)
    f = np.array([0.1, -0.2, 0.3], dtype=np.float32)
    np.testing.assert_allclose(to_float32_mono(f), f, atol=1e-7)


def test_int32_and_uint8_scaling():
    i32 = np.array([0, 2147483647, -2147483648], dtype=np.int32)
    out = to_float32_mono(i32)
    assert -1.001 <= out.min() and out.max() <= 1.001
    u8 = np.array([0, 128, 255], dtype=np.uint8)
    np.testing.assert_allclose(to_float32_mono(u8), [-1.0, 0.0, 127 / 128], atol=1e-6)


def test_stereo_downmix():
    stereo = np.array([[1.0, -1.0], [0.5, 0.5]], dtype=np.float32)
    np.testing.assert_allclose(to_float32_mono(stereo), [0.0, 0.5], atol=1e-6)


def test_bad_dtype_rejected():
    with pytest.raises(TypeError):
        to_float32_mono(np.array([1 + 2j], dtype=np.complex64))


def test_resample_length_and_noop():
    x = np.sin(np.linspace(0, 10, 16000)).astype(np.float32)
    assert resample(x, 16000, 16000) is x or len(resample(x, 16000, 16000)) == len(x)
    y = resample(x, 16000, 8000)
    assert abs(len(y) - 8000) <= 1
    z = resample(x, 8000, 16000)
    assert abs(len(z) - 32000) <= 1


def test_read_wav(speech_wav_path):
    audio, sr = read_wav(speech_wav_path)
    assert sr == 16000
    assert audio.dtype == np.float32
    assert audio.ndim == 1
    assert np.abs(audio).max() <= 1.0
    assert len(audio) / sr > 5  # ~11s clip


def test_resample_falls_back_without_scipy(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "scipy", None)
    monkeypatch.setitem(sys.modules, "scipy.signal", None)
    x = np.sin(np.arange(8000) / 10).astype(np.float32)
    expected = np.interp(np.linspace(0, 7999, 16000), np.arange(8000), x).astype(np.float32)
    np.testing.assert_array_equal(resample(x, 8000, 16000), expected)


def test_stereo_int16_scaled_like_mono():
    mono = np.array([0, 12000, -24000, 32767, -32768], dtype=np.int16)
    stereo = np.stack([mono, mono], axis=1)
    out = to_float32_mono(stereo)
    assert out.dtype == np.float32
    assert np.allclose(out, to_float32_mono(mono))
    assert np.abs(out).max() <= 1.0


@pytest.mark.parametrize("dtype", [np.float32, np.int16])
@pytest.mark.parametrize("shape", [(2, 16000), (1, 16000)])
def test_channels_first_array_raises(dtype, shape):
    from vadonnx.audio import load_audio

    x = np.zeros(shape, dtype=dtype)
    with pytest.raises(ValueError, match="channels-first, expected .samples, channels."):
        to_float32_mono(x)
    with pytest.raises(ValueError, match="channels-first"):
        load_audio(x, 16000)


def test_channels_first_rejected_by_process_chunk():
    from vadonnx.base import VADModel

    class Dummy(VADModel):
        def __init__(self):
            super().__init__(sample_rate=16000, frame_size=512)

        def _infer_frame(self, frame):
            return 0.0

    with pytest.raises(ValueError, match="channels-first"):
        Dummy().process_chunk(np.zeros((2, 16000), np.float32))


@pytest.mark.parametrize("shape", [(16000, 2), (16000, 1), (4, 2), (2, 8), (9, 9)])
def test_samples_first_and_small_arrays_still_load(shape):
    from vadonnx.audio import load_audio

    x = np.full(shape, 0.5, dtype=np.float32)
    out, sr = load_audio(x, 16000)
    assert out.shape == (shape[0],)
    assert sr == 16000
    np.testing.assert_allclose(out, 0.5)
