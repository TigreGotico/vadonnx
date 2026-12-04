import dataclasses
import hashlib
import json

import pytest

from vadonnx import IOSignature, ModelSpec, list_models, register_model
from vadonnx.registry import BUILTIN, get_backend, get_spec


def test_builtins_present():
    names = list_models()
    for n in ("silero", "silero-8k", "ten", "fsmn", "marblenet", "speechbrain", "pyannote"):
        assert n in names


def test_get_spec_builtin():
    spec = get_spec("silero")
    assert spec is not None
    assert spec.bundled == "silero_vad.onnx"
    assert spec.signature.sample_rate == 16000


def test_unknown_spec():
    assert get_spec("does-not-exist") is None


def test_register_custom_model():
    spec = ModelSpec(
        name="my-test-vad",
        signature=IOSignature(sample_rate=16000, frame_size=512),
        bundled="silero_vad.onnx",
    )
    register_model(spec)
    assert "my-test-vad" in list_models()
    assert get_spec("my-test-vad") is spec


def test_get_backend_onnx():
    from vadonnx.onnx_backend import OnnxVAD

    assert get_backend("onnx") is OnnxVAD


def test_get_backend_dotted_path():
    cls = get_backend("vadonnx.onnx_backend:OnnxVAD")
    from vadonnx.onnx_backend import OnnxVAD

    assert cls is OnnxVAD


def test_get_backend_unknown():
    with pytest.raises(KeyError):
        get_backend("nope")


def test_plugin_discovery(monkeypatch):
    """Entry-point models are discovered and merged into the registry."""
    import importlib.metadata as md

    import vadonnx.registry as reg

    spec = ModelSpec(name="plugin-vad",
                     signature=IOSignature(sample_rate=16000, frame_size=512),
                     hf_repo="x/y", filename="m.onnx")

    class FakeEP:
        name = "plugin-vad"

        def load(self):
            return spec

    def fake_eps(*args, **kwargs):
        return [FakeEP()] if kwargs.get("group") == "vadonnx.models" else []

    monkeypatch.setattr(md, "entry_points", fake_eps)
    monkeypatch.setattr(reg, "_PLUGINS_LOADED", False)
    monkeypatch.setattr(reg, "_PLUGIN_SPECS", {})
    monkeypatch.setattr(reg, "_PLUGIN_BACKENDS", {})
    reg.discover_plugins()
    assert reg.get_spec("plugin-vad") is spec
    assert "plugin-vad" in list_models()


# (backend, hf_repo, filename, revision, license) of every built-in, as shipped.
_BUILTIN_PINS = {
    "silero": ("onnx", "TigreGotico/silero-vad-onnx", "silero_vad.onnx", "fbcc454c02e349042822de4a9c500df0179c080b", "MIT"),
    "silero-op15": ("onnx", "TigreGotico/silero-vad-onnx", "silero_vad_16k_op15.onnx", "60821c708b09ff913bde53744fc6cc1c2891d133", "MIT"),
    "silero-8k": ("onnx", "TigreGotico/silero-vad-onnx", "silero_vad.onnx", "fbcc454c02e349042822de4a9c500df0179c080b", "MIT"),
    "ten": ("ten", "TigreGotico/ten-vad-onnx", "ten-vad.onnx", "225df9e0b79788bb5ee037e62e7fb22f7993c882", "Apache-2.0 with TEN additional conditions"),
    "fsmn": ("fsmn", "TigreGotico/fsmn-vad-onnx", "model.onnx", "2216bade214cd80e818bce2c823c878dba117898", "FunASR Model License 1.1"),
    "fsmn-quant": ("fsmn", "TigreGotico/fsmn-vad-onnx", "model_quant.onnx", "2216bade214cd80e818bce2c823c878dba117898", "FunASR Model License 1.1"),
    "marblenet": ("marblenet", "TigreGotico/frame-vad-marblenet-onnx", "marblenet.onnx", "e8786fe74e055954901eb553cc9c3145323981cc", "NVIDIA-OpenModelLicense"),
    "marblenet-int8": ("marblenet", "TigreGotico/frame-vad-marblenet-onnx", "marblenet_int8.onnx", "e8786fe74e055954901eb553cc9c3145323981cc", "NVIDIA-OpenModelLicense"),
    "speechbrain": ("speechbrain", "TigreGotico/sb-vad-crdnn-onnx", "sb_vad_crdnn.onnx", "61e5b4cbcffb6eac7770292ba84609164ea66b3d", "Apache-2.0"),
    "pyannote": ("pyannote", "TigreGotico/pyannote-segmentation-3.0-onnx", "model.onnx", "dd19a60106a77a38aa2eea2ab07338ce2e21634f", "MIT"),
    "pyannote-int8": ("pyannote", "TigreGotico/pyannote-segmentation-3.0-onnx", "model_int8.onnx", "dd19a60106a77a38aa2eea2ab07338ce2e21634f", "MIT"),
    "pulsevad": ("pulsevad", None, "pulsevad_2.1k_int8.onnx", None, "MIT"),
    "pulsevad-fp32": ("pulsevad", None, "pulsevad_2.1k.onnx", None, "MIT"),
    "pulsevad-81k": ("pulsevad", None, "pulsevad_teacher_81k.onnx", None, "MIT"),
}

# sha256 of the JSON of every built-in ModelSpec (signature included), as shipped.
_BUILTIN_DIGEST = "fbe199462e224af74783e7fd92fade3f496dd01a778b39ab89678954f913fc29"


def test_builtin_pins():
    assert list(BUILTIN) == list(_BUILTIN_PINS)
    for name, spec in BUILTIN.items():
        assert spec.name == name
        got = (spec.backend, spec.hf_repo, spec.filename, spec.revision, spec.license)
        assert got == _BUILTIN_PINS[name]


def test_builtin_digest():
    data = {k: dataclasses.asdict(v) for k, v in BUILTIN.items()}
    assert hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest() == _BUILTIN_DIGEST


def test_model_spec_is_read_only():
    spec = get_spec("silero")
    with pytest.raises(dataclasses.FrozenInstanceError):
        spec.name = "renamed"
    with pytest.raises(dataclasses.FrozenInstanceError):
        spec.signature.sample_rate = 8000
