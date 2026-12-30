# VoxCPM2 on Intel Arc A770

Aila includes a **native VoxCPM2 TTS engine** for Intel Arc A770 (DG2). Runtime inference is C++/SYCL and uses Aila/Aurex kernels only; it does not call Python `voxcpm`, PyTorch, ComfyUI, or ggml. The engine is available through the standalone `AilaVoxCPM2Tts.exe` diagnostic CLI and through `AilaServer`'s `--tts-model` path and OpenAI-compatible `POST /v1/audio/speech`.

## What is implemented

- 28-layer TSLM, 8-layer RALM, 12-layer LocEnc, 12-layer LocDiT (10-step CFM, CFG 2.0 by default), and AudioVAE V2.
- Zero-shot voice design; reference-only cloning; reference + transcript ultimate cloning; inline style instructions.
- 48 kHz mono output, optional fixed seed (random when omitted on the server/WebUI), and a content-addressed reference cache.
- Per-patch streaming output through `voxcpm2::Engine::SynthesisOptions::on_audio`, `InferenceEngine::synthesizeSpeechStream`, `aila_synthesize_stream_ex`, and `Aila.exe --stream-tts`.
- Continuous flow-matching controls: `inference_timesteps` (1..100, default 10), `cfg_value` ((0, 10], default 2.0), and `max_patches` (0 = automatic, cap 2000). The default 10-step/CFG-2.0 path uses a captured SYCL command graph; non-default values use the eager path.
- AilaServer/WebUI integration: automatic model detection, a VoxCPM2-specific TTS panel, persistent reference-file state, reference audition, and C API/HTTP parameter plumbing.

## Model assets

The official model directory is unchanged. Aila requires one derived VAE weight file next to it:

| Path | Contents |
|---|---|
| `models\VoxCPM2` | Official VoxCPM2 files: `config.json`, tokenizer, `model.safetensors`, `audiovae.pth` |
| `models\VoxCPM2-aila\vae_f32.safetensors` | Derived AudioVAE weights with folded weight normalization (required) |

Download the official model, for example with ModelScope:

```powershell
modelscope download --model OpenBMB/VoxCPM2 --local-dir models\VoxCPM2
```

or with the Hugging Face CLI:

```powershell
huggingface-cli download OpenBMB/VoxCPM2 --local-dir models\VoxCPM2
```

Convert the VAE weights once. This needs `torch` and `safetensors` in a Python environment:

```powershell
python tools\voxcpm2\convert_vae_weights.py --model-dir models\VoxCPM2
```

By default this writes `models\VoxCPM2-aila\vae_f32.safetensors` and its manifest. Use `--output-dir` to place the derived directory elsewhere. The engine expects the derived directory to be a sibling of the model directory, named `VoxCPM2-aila`.

Original model weights are not included in the repository.

## Build and tests

Build with the repository's standard oneAPI 2026.2 / DG2 setup. The commands below show the development build layout used during bring-up; adjust the build directory names to match your configuration.

```powershell
pwsh -NoProfile -File build.ps1 -BuildDir build-refactor `
  -Targets AilaVoxCPM2Tts,AilaWorker,Aila
pwsh -NoProfile -File tools\server\build.ps1 -BuildRoot build-server-out `
  -DependencyRoot ../build-deps -SkipDependencies
```

Manual parity targets:

```powershell
pwsh -NoProfile -File build.ps1 -BuildDir build-refactor `
  -Targets AilaVoxCPM2LayerTests,AilaVoxCPM2EngineTests
```

The two parity executables are developer harnesses that take the model directory and a captured official-reference dump as arguments:

```powershell
.\build-refactor\AilaVoxCPM2LayerTests.exe models\VoxCPM2 <oracle-dir>
.\build-refactor\AilaVoxCPM2EngineTests.exe models\VoxCPM2 <oracle-dir>
```

`AilaVoxCPM2EngineTests` also checks that block and streamed output are sample-identical. The oracle dumps are local validation artifacts and are not committed.

## CLI usage

```powershell
# Zero-shot voice design
AilaVoxCPM2Tts.exe --model-dir models\VoxCPM2 --text "Hello." --out out.wav --seed 42

# Ultimate cloning: --ref uses a same-stem .txt as the reference transcript when present
AilaVoxCPM2Tts.exe --model-dir models\VoxCPM2 --text "Hello." --ref voice.wav --out clone.wav --seed 42

# Inline style instruction (pass the description without adding parentheses yourself)
AilaVoxCPM2Tts.exe --model-dir models\VoxCPM2 --text "Hello." --ref voice.wav `
  --control "slightly faster, cheerful tone" --out control.wav --seed 42 --repeat 2
```

`--language` is not part of the VoxCPM2 interface; the model handles language automatically. If `--ref` is supplied without `--ref-text` and no same-stem `.txt` exists, Aila uses reference-only cloning. The standalone CLI currently requires ASCII paths for reference audio and output because Aila's existing `load_audio`/`save_wav` use narrow paths. Target text, `--control`, and `--ref-text` are UTF-8. The standalone diagnostic CLI defaults to seed 42; the server/WebUI path uses a random seed when no seed is supplied.

## HTTP server, C API, and streaming

Build the worker and server, then start a TTS-only server with the VoxCPM2 model:

```powershell
.\build-server-out\AilaServer.exe --tts-model models\VoxCPM2 `
  --worker .\build-refactor\AilaWorker.exe --host 127.0.0.1 --port 9082
```

`POST /v1/audio/speech` accepts the regular Aila TTS request fields plus VoxCPM2 flow-matching controls:

```json
{
  "input": "Today we stop here; tomorrow we continue.",
  "reference_audio_base64": "<wav base64>",
  "reference_audio_ext": "wav",
  "reference_text": "<reference transcript>",
  "instruct": "slightly faster, cheerful tone",
  "seed": 42,
  "inference_timesteps": 10,
  "cfg_value": 2.0,
  "max_patches": 0,
  "response_format": "wav"
}
```

- `seed`, `inference_timesteps`, `cfg_value`, and `max_patches` are optional. Without a seed the server picks a random seed and logs `[VoxCPM2] random seed=...`; use that value to reproduce a take. `max_patches=0` means automatic from the target token count (capped at 2000).
- `response_format=wav` returns a 48 kHz mono PCM16 WAV. `response_format=pcm` is raw 48 kHz mono PCM16.
- C API: `AilaTTSOptions` has added `inference_timesteps`, `cfg_value`, and `max_patches` fields after the existing fields. Zero means the defaults above. `aila_synthesize_stream_ex` and the worker streaming path now accept VoxCPM2 as well; streamed samples are 48 kHz mono float32.
- `Aila.exe` accepts `--stream-tts` (raw PCM is written to stdout) and an optional WAV path via `--output-wav`, along with `--seed` for reproducibility. The standalone `AilaVoxCPM2Tts.exe` CLI does not accept `--stream-tts` or `--output-wav`; it accepts `--model-dir`, `--text`, `--out`, `--ref`, `--ref-text`, `--control`, `--seed`, and `--repeat`.
- `temperature`, `top_p`, `top_k`, `repetition_penalty`, and `max_tokens` are Qwen3TTS token-sampling parameters and are not used by the continuous VoxCPM2 model. They remain in the Qwen3TTS UI and API.
- Streaming is not exposed by `/v1/audio/speech` or the WebUI for either TTS backend; both expose the non-streaming endpoint.

### Style-instruction mode rule

VoxCPM2 2.0.3 applies inline parenthesized style instructions in reference-only controllable cloning. In ultimate cloning (`prompt_wav + prompt_text + reference_wav`) the instruction is read as target text. The engine therefore selects modes as follows:

- Reference audio, no style instruction: `reference_text` present -> ultimate cloning; absent -> reference-only cloning.
- Reference audio plus style instruction: controllable reference-only cloning; any supplied `reference_text` is ignored for prompt continuation. This prevents the instruction from being spoken.
- No reference audio: zero-shot voice design; a style slot works as the inline prefix.

### WebUI

- The Media Lab TTS tab auto-detects the loaded TTS model from AilaServer health (`modality_models.tts`) and switches its field set.
- The VoxCPM2 panel shows Text, Reference Audio, Reference Transcript, Style/Voice Description, Seed, and Output Format. Its advanced section exposes `inference_timesteps`, `cfg_value`, and `max_patches`. Qwen-only fields are hidden and not sent.
- The Qwen3TTS panel keeps its existing Voice/Language/Clone mode/Temperature/Top-p/Top-k/Repetition penalty/Max-tokens fields and also gets a seed field.
- Seed is optional in both panels. A blank seed means a random take; an integer fixes it. The label and placeholder say so.
- Selecting reference audio shows an inline audio player. The selected `File` is stored in the UI state and survives panel re-renders and further generations. Clear releases the old object URL. A full page refresh still resets the form, as with the other TTS fields.
- The Synthesize button is placed directly below the text box, before the parameter grid, so it remains visible next to the result area without scrolling.

## Known quality notes

- HTTP PCM16 conversion matches the float32 CLI output to a maximum absolute difference of about `4e-5` (`rel L2 <= 2.44e-4`). All outputs are 48 kHz mono, with no clipping or significant DC offset. File format is not the source of perceived hiss.
- Official PyTorch CPU outputs and native Aila outputs both vary noticeably in loudness and high-frequency content across seeds. In a three-seed comparison the >8 kHz energy share was not systematically higher on Aila; the reference model itself can produce breathy/sibilant takes or low-level residual between words. This is a model-sampling characteristic, not a deterministic engine or PCM16 bug.
- Noisy, reverberant, or long synthetic reference audio is cloned and amplified. Prefer a clean 3–10 s single-speaker reference. The UI audio player exists to audition the selected reference.
- When style control is not needed, leaving `instruct` empty and filling the reference transcript (ultimate cloning) generally gives higher timbre fidelity than reference-only controllable cloning.
- VoxCPM2 has no `temperature`/`top_k` token sampler; use seed, CFG, and inference-step count for variation/quality trade-offs.
- NF4 was evaluated during development and rejected (DiT NF4 was slower and drifted; LM NF4 could save time but had unverified quality). The final engine supports BF16 LM/DiT + FP32 VAE only.

## Numerical parity and A770 performance

Fixed-noise comparison against official PyTorch CPU BF16:

| Stage | relative L2 | cosine |
|---|---:|---:|
| base_lm prefill | 0.01005 | 0.999951 |
| first CFM patch (DiT) | 0.01012 | 0.999949 |
| first DiT estimator | 0.00743 | 0.999972 |
| zero-shot 4-patch latent | 0.01428 | 0.999899 |
| AudioVAE decode (official latent) | 0.0000031 | 1.000000 |
| AudioVAE reference encode | 0.000118 | 1.000000 |
| ultimate clone latent (3 context patches) | 0.00565 | 0.999984 |
| ultimate clone final PCM | 0.00105 | 0.999999 |

A770 16 GB, BF16, official 10 steps/CFG 2.0, seed 42, fully warmed, excluding model load (the benchmark rows below use the dev build; RTF = full `synthesize` wall time / output seconds):

| Case | Audio s | synth s | RTF | Peak VRAM |
|---|---:|---:|---:|---:|
| zero-shot short | 0.80 | 0.371 | 0.464 | 5.51 GB |
| zero-shot medium | 3.04 | 1.375 | 0.452 | 6.20 GB |
| zero-shot long | 4.80 | 2.164 | 0.451 | 6.75 GB |
| clone short (warm reference cache) | 1.92 | 0.902 | 0.470 | 6.01 GB |
| controllable clone (warm reference cache) | 2.08 | 1.008 | 0.484 | 5.99 GB |

Cold reference encoding was RTF 0.718 for the short clone and 0.630 for the controllable clone; warm-cache values are shown above. The reference cache stores VAE features and LocEnc 2048-d embeddings keyed by the SHA-256 of the 16 kHz samples plus padding side, with 8 entries. It is not a TSLM KV cache; reference-prefix prefill is still recomputed per request. Restarting the worker clears the cache. It is not a persistent on-disk cache.

## Verification performed

- `AilaVoxCPM2LayerTests` and `AilaVoxCPM2EngineTests` passed (parity numbers above; `dit_graph_ready=1`).
- Block vs stream: zero-shot and reference-clone samples are identical (`max_abs=0`); CLI `--stream-tts` and blocking WAVs have the same SHA-256.
- HTTP: zero-shot, ultimate clone, and controllable clone returned HTTP 200 and 48 kHz WAV; VoxCPM2 `inference_timesteps`, `cfg_value`, and `max_patches` changes were observable in the output; the default graph path was preserved.
- Long-form zero-shot (`seed=42`): a 1066-character / 741-token prompt (2000-patch allowance) returned 193.12 s of 48 kHz audio in 85.21 s, RTF 0.441. AudioVAE decode now retires its intermediates per dependent block instead of retaining every intermediate until the whole waveform is decoded.
- WebUI with Edge headless/CDP: auto-detected VoxCPM2 fields, no Qwen-only fields, reference player present, reference audio persisted over two consecutive generations, blank seed produced different hashes, fixed seed produced identical hashes, and all VoxCPM2 advanced fields reached the request.
- Qwen3TTS-12Hz-0.6B regression: `/v1/audio/speech` still returns 24 kHz WAV; WebUI still renders the Qwen fields.
- `AilaTokenizerRegressionTests` passed.

## Constraints

- 48 kHz mono. No HTTP/WebUI streaming endpoint (same as Qwen3TTS in Aila); streaming is available at the engine, C API, worker, and CLI layers.
- One request at a time per TTS worker; `MediaWorkerClient` serializes requests. No TTS batching, LoRA, training, or automatic ASR reference transcription. Qwen3TTS does not provide these either.
- English/Chinese mixed text is handled by the VoxCPM2 tokenizer; normalization follows the official whitespace handling.
- Reference and output local paths in the standalone CLI should be ASCII because of existing narrow-path audio I/O in Aila. HTTP upload via base64 is unaffected.
- Non-default timesteps/CFG bypass the captured graph. The fastest measured path is the default 10-step/CFG-2.0 path.
- The `max_patches` default is capped at 2000; prompts whose text tokens reach the 4096-token context limit are rejected instead of being truncated.
- VoxCPM2 can produce speech that sounds breathy or slightly noisy on some takes; try another random seed and/or a cleaner reference. The parity results show the native engine follows the official model closely under fixed noise.

## Files

- Engine: `src/models/audio/voxcpm2/VoxCPM2Engine.*`, `src/models/audio/voxcpm2/VoxCPM2Layers.*`, `src/models/audio/voxcpm2/VoxCPM2DiT.*`, `src/models/audio/voxcpm2/VoxCPM2LocEnc.*`, `src/models/audio/voxcpm2/VoxCPM2FSQ.*`, `src/audio/VoxCPM2AudioVAE.*`, `src/ops/audio/VoxCPM2Ops.*`.
- CLI: `tools/voxcpm2/voxcpm2_tts.cpp`; VAE converter: `tools/voxcpm2/convert_vae_weights.py`.
- Tests: `tests/models/VoxCPM2LayerTests.cpp`, `tests/models/VoxCPM2EngineTests.cpp`.
