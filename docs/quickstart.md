# Quickstart
<!-- agent-hint
covers: segments, per-frame probabilities, chunk streaming and segment tuning on one WAV file
source: vadonnx/base.py, vadonnx/segment.py, vadonnx/audio.py, test/resources/speech.wav
generated: no
verify: cd test/resources && awk '/^```python/{f=1;next}/^```/{f=0}f' ../../docs/quickstart.md | python3 - | diff - <(awk '/^```text/{f=1;next}/^```/{f=0}f' ../../docs/quickstart.md)
see: streaming.md, api.md
-->

This page finds speech in one WAV file in three ways: as segments, as per-frame probabilities and as a stream of chunks. The examples read `test/resources/speech.wav`, an 11-second 16 kHz clip. Run them from `test/resources/`.

## Example

```python
import numpy as np
from vadonnx import load_vad, list_models
from vadonnx.audio import read_wav

audio, sr = read_wav("speech.wav")
vad = load_vad("silero")

for seg in vad.get_speech_segments(audio, sample_rate=sr):
    print(f"{seg.start:.2f}s -> {seg.end:.2f}s ({seg.duration:.2f}s)")

probs = vad.probabilities(audio, sample_rate=sr)
print(probs.shape, vad.frame_duration)

pcm = (audio * 32767).astype(np.int16).tobytes()
vad.reset()
speech = 0
chunks = range(0, len(pcm), 3200)
for i in chunks:
    if vad.process_chunk(pcm[i:i + 3200], sample_rate=sr) >= vad.threshold:
        speech += 1
print(speech, "of", len(chunks), "chunks hold speech")

segments = vad.get_speech_segments(
    audio, sample_rate=sr,
    threshold=0.5,
    min_speech_duration=0.25,
    min_silence_duration=0.1,
    max_speech_duration=30.0,
    speech_pad=0.03,
)
print(len(segments), "segments")
print(list_models())
```

```text
0.32s -> 2.27s (1.95s)
3.27s -> 3.87s (0.60s)
3.94s -> 4.45s (0.51s)
5.38s -> 7.68s (2.30s)
8.16s -> 10.62s (2.46s)
(344,) 0.032
76 of 110 chunks hold speech
5 segments
['fsmn', 'fsmn-quant', 'marblenet', 'marblenet-int8', 'pulsevad', 'pulsevad-81k', 'pulsevad-fp32', 'pyannote', 'pyannote-int8', 'silero', 'silero-8k', 'silero-op15', 'speechbrain', 'ten']
```

## Steps

1. Install the library: `uv pip install vadonnx`. The `silero` model is in the wheel, so the example needs no network.
2. Read the audio with `read_wav`. It gives mono `float32` samples and the sample rate of the file.
3. Call `get_speech_segments` to get a list of `SpeechSegment` objects, with `start` and `end` in seconds.
4. Call `probabilities` to get one speech probability for each model frame. Silero uses 32 ms frames, so the 11-second clip gives 344 values.
5. For live audio, call `reset`, then `process_chunk` for each chunk. A chunk can be `int16` PCM bytes or a numpy array. Chunks do not have to align to the model frame. The model keeps the samples that are left over for the next call.
6. To tune the segments, give the options of the table below to `get_speech_segments`.

## Segment options

| Option | Unit | Effect |
| :--- | :--- | :--- |
| `threshold` | probability | A frame at or above this value starts speech |
| `neg_threshold` | probability | A frame below this value ends speech. Default: `threshold - 0.15`, not below 0.01 |
| `min_speech_duration` | seconds | A segment shorter than this is dropped |
| `min_silence_duration` | seconds | The silence that ends a segment |
| `max_speech_duration` | seconds | A longer segment is split |
| `speech_pad` | seconds | The padding added to each side of a segment |

`list_models()` gives each model name. Load another model by name, for example `load_vad("silero-8k")` for 8 kHz audio. [Backends](backends.md) gives the details of each model.

---
[← Installation](installation.md) · [Home](index.md) · [Streaming →](streaming.md)
