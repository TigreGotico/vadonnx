# vadonnx documentation
<!-- agent-hint
covers: the reading order of the vadonnx docs, and one quickstart with its output
source: vadonnx/api.py, vadonnx/registry.py, test/resources/speech.wav
generated: no
verify: cd test/resources && awk '/^```python/{f=1;next}/^```/{f=0}f' ../../docs/index.md | python3 - | diff - <(awk '/^```text/{f=1;next}/^```/{f=0}f' ../../docs/index.md)
see: quickstart.md, backends.md
-->

vadonnx finds speech in audio with 14 voice activity detection (VAD) models, all through one API and ONNX Runtime.

## Quickstart

Install the library with `uv pip install vadonnx`. The `silero` model is in the wheel, so this example needs no network. It reads `test/resources/speech.wav`, an 11-second clip:

```python
from vadonnx import load_vad
from vadonnx.audio import read_wav

audio, sr = read_wav("speech.wav")
vad = load_vad("silero")
for seg in vad.get_speech_segments(audio, sample_rate=sr):
    print(f"{seg.start:.2f}s -> {seg.end:.2f}s")
```

```text
0.32s -> 2.27s
3.27s -> 3.87s
3.94s -> 4.45s
5.38s -> 7.68s
8.16s -> 10.62s
```

## Pages

| Page | What you get |
| :--- | :--- |
| [Installation](installation.md) | The install command, the extras and the model cache |
| [Quickstart](quickstart.md) | Segments, per-frame probabilities, streaming and the tuning options |
| [Streaming](streaming.md) | `process_chunk`, `flush`, `reset` and the frame timing |
| [Custom models](custom_models.md) | How to drive any VAD ONNX graph with an `IOSignature` |
| [Backends](backends.md) | The frontend, frame size and default threshold of each model |
| [Plugins](plugins.md) | How a package adds models and backends through entry points |
| [Conversion](conversion.md) | How the maintainer exports and publishes each model |
| [Licensing](licensing.md) | The licence terms of each model |
| [API reference](api.md) | Every public function and class |
| [Benchmark](../benchmark/README.md) | Accuracy against labelled datasets and classical baselines |
