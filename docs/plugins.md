# Plugins
<!-- agent-hint
covers: how a package adds models and backends through entry points, and which name wins
source: vadonnx/registry.py
generated: no
verify: python3 -c "from vadonnx import register_model,ModelSpec,IOSignature;from vadonnx.registry import get_spec;register_model(ModelSpec(name='silero',signature=IOSignature(sample_rate=8000,frame_size=256)));assert get_spec('silero').signature.sample_rate==8000"
see: custom_models.md
-->

Third-party packages can add models and backends to `vadonnx` without forking, via
Python entry points. They are discovered lazily the first time you call `list_models()`
or load an unknown model.

## Register a model

Expose a `ModelSpec` (or a zero-arg callable returning one) in the `vadonnx.models`
group:

```toml
# in your package's pyproject.toml
[project.entry-points."vadonnx.models"]
my-vad = "my_pkg.registry:SPEC"
```

```python
# my_pkg/registry.py
from vadonnx import ModelSpec, IOSignature
SPEC = ModelSpec(
    name="my-vad",
    signature=IOSignature(sample_rate=16000, frame_size=512, audio_layout="BT"),
    hf_repo="me/my-vad-onnx", filename="model.onnx",
)
```

## Register a backend

If your model needs custom Python glue (beyond a declarative signature), expose a
`VADModel` subclass in the `vadonnx.backends` group and reference it from a spec's
`backend` field:

```toml
[project.entry-points."vadonnx.backends"]
mybackend = "my_pkg.backend:MyVAD"
```

```python
# spec referencing it
ModelSpec(name="my-vad", backend="mybackend", signature=..., hf_repo=...)
```

The `backend` field also accepts a dotted path (`"my_pkg.backend:MyVAD"`) directly.

## Precedence

When two sources give the same name, a model from `register_model` wins over a built-in model, and a built-in model wins over a plugin model. `list_models()` gives the names from all three sources.

---
[← Backends](backends.md) · [Home](index.md) · [Conversion →](conversion.md)
