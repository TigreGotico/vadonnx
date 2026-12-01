# AGENTS.md

vadonnx loads voice activity detection (VAD) models behind one API and runs them with ONNX Runtime. The runtime depends only on `numpy`, `onnxruntime` and `huggingface_hub`.

## Map

| Path | Contents |
| :--- | :--- |
| `vadonnx/api.py` | `load_vad`: resolves a name, a path or a URL to a `VADModel` |
| `vadonnx/registry.py` | `ModelSpec`, the built-in models with their pinned revisions, plugin discovery |
| `vadonnx/base.py` | `VADModel`: buffering, `process_chunk`, `probabilities`, `get_speech_segments` |
| `vadonnx/onnx_backend.py` | The generic engine that an `IOSignature` drives |
| `vadonnx/signature.py` | `IOSignature` |
| `vadonnx/backends/` | Backends with their own frontend: fsmn, marblenet, pulsevad, pyannote, speechbrain, ten |
| `vadonnx/features.py`, `vadonnx/audio.py` | Feature frontends, WAV reading and resampling |
| `vadonnx/segment.py` | `probs_to_segments` |
| `vadonnx/resolver.py` | Download and cache (`$XDG_DATA_HOME/vadonnx`) |
| `vadonnx/data/` | The bundled Silero graph and the frontend assets |
| `vadonnx/convert/`, `scripts/` | Maintainer export and publish tools |
| `benchmark/` | The benchmark runners, result files and `REPORT.md` |
| `test/` | The test suite; `test/resources/speech.wav` is the shared clip |

## Setup and tests

```bash
uv venv && uv pip install --prerelease=allow -e ".[test,fsmn]"
.venv/bin/python -m pytest -q test/test_api.py
```

CI runs the full `test/` suite on Python 3.10 to 3.14.

## Rules the repo enforces

- `benchmark/results/REPORT.md` is the render of the committed result files. After a change to a result file, run `python benchmark/report.py` and commit the report (`test/test_docs.py`).
- Each Hugging Face download is pinned to a commit in `ModelSpec.revision`. Each PulseVAD file is pinned to a commit URL and checked by its `sha256`.
- The runtime adds no dependency. A frontend that needs a package goes in an extra (`fsmn`).
- Each docs page carries an agent hint whose `verify` command runs its examples. Run it from the repository root with the package installed.
