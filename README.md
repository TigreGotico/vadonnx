# vadonnx
<!-- agent-hint
covers: what vadonnx does, how to install it, one example with its output, the model list and the docs map
source: pyproject.toml, vadonnx/api.py, vadonnx/registry.py, vadonnx/cli.py, test/resources/speech.wav
generated: no
verify: cd test/resources && awk '/^```python/{f=1;next}/^```/{f=0}f' ../../README.md | python3 - | diff - <(awk '/^```text/{f=1;next}/^```/{f=0}f' ../../README.md)
see: docs/index.md
-->

vadonnx finds speech in audio. It loads many Voice Activity Detection (VAD) models behind one API, and runs each model through [ONNX Runtime](https://onnxruntime.ai/). One interface gives streaming and batch results, and it accepts the same audio formats for every model.

```python
from vadonnx import load_vad
from vadonnx.audio import read_wav

audio, sr = read_wav("speech.wav")       # test/resources/speech.wav, 11 s
vad = load_vad("silero")                 # in the wheel, works offline
print(vad.get_speech_segments(audio, sample_rate=sr)[:2])
print(len(vad.probabilities(audio, sample_rate=sr)), "frames of", vad.frame_duration, "s")
```

```text
[SpeechSegment(start=0.322, end=2.27), SpeechSegment(start=3.266, end=3.87)]
344 frames of 0.032 s
```

## Why

Every VAD ships its own loader, audio format, feature pipeline, and state handling.
`vadonnx` hides that behind one `VADModel` interface. Feed it audio (raw `int16`
bytes, numpy arrays, any sample rate) and get back per-frame speech probabilities or
ready-made speech segments. An [`IOSignature`](docs/custom_models.md) describes each
model declaratively, so a single generic engine drives most of them, and you can point
the same API at any custom `.onnx` file.

- **Lightweight runtime**: only `numpy`, `onnxruntime`, and `huggingface_hub`.
- **Offline by default**: a small Silero model is bundled in the wheel.
- **Streaming and batch**: `process_chunk()` for live audio, `get_speech_segments()` and
  `probabilities()` for whole buffers.
- **Bring your own model**: load any ONNX VAD by path or URL with a signature.
- **Extensible**: third parties register backends and models through entry points.

## Install

```bash
uv pip install vadonnx          # runtime (numpy + onnxruntime + huggingface_hub)
uv pip install "vadonnx[mic]"   # + microphone examples
```

## Models

| name | rate | notes |
|------|------|-------|
| `silero` / `silero-8k` / `silero-op15` | 16k / 8k / 16k | bundled default, raw PCM |
| `marblenet` / `marblenet-int8` | 16k | NVIDIA NeMo Frame-VAD, multilingual ([license](docs/licensing.md)) |
| `pyannote` / `pyannote-int8` | 16k | pyannote segmentation-3.0, windowed |
| `fsmn` / `fsmn-quant` | 16k | FunASR FSMN-VAD, needs `vadonnx[fsmn]` ([license](docs/licensing.md)) |
| `speechbrain` | 16k | SpeechBrain CRDNN, LibriParty-trained |
| `ten` | 16k | feature extractor provided by TEN's native library ([license](docs/licensing.md), not permissive) |
| `pulsevad` / `pulsevad-fp32` / `pulsevad-81k` | 16k | PulseVAD tiny causal CNN, 200 ms windows |

See [docs/backends.md](docs/backends.md) for per-model detail and the
[benchmark](benchmark/results/REPORT.md) for measured comparisons across datasets,
including WebRTC and energy baselines.

Models other than the bundled Silero are downloaded on first use from the
[`TigreGotico`](https://huggingface.co/TigreGotico) HuggingFace org and cached under
`$XDG_DATA_HOME/vadonnx`. The PulseVAD models download from a pinned commit of the
upstream GitHub repository, and a sha256 digest checks each file. See [docs/backends.md](docs/backends.md) for per-model detail
and the frontend notes.

## CLI

```bash
vadonnx list                       # list available models
vadonnx probe silero               # print a model's ONNX input/output signature
vadonnx segment speech.wav         # print detected speech segments of a WAV
```

## Documentation

Start at [docs/index.md](docs/index.md).

- [Quickstart](docs/quickstart.md)
- [Streaming](docs/streaming.md)
- [Custom models & `IOSignature`](docs/custom_models.md)
- [Backends](docs/backends.md)
- [Plugins](docs/plugins.md)
- [Model conversion](docs/conversion.md)
- [Licensing](docs/licensing.md)
- [API reference](docs/api.md)

## Related projects

- [TigreGotico/phoonnx](https://github.com/TigreGotico/phoonnx): multilingual phonemization and ONNX text-to-speech, the TTS counterpart to `vadonnx`.
- [TigreGotico/onnx-asr](https://github.com/TigreGotico/onnx-asr): offline speech recognition on ONNX models.

## License

Apache-2.0. Bundled and downloaded model weights retain their upstream licenses. See
[docs/licensing.md](docs/licensing.md).
