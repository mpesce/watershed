# Watershed

An iPhone/iPad app that runs **PrismML Bonsai‑27B (1‑bit)** on-device with MLX and serves it as
an **OpenAI-compatible API on port 33327**. The model is bundled inside the app; nothing is
downloaded at runtime.

- Model: `prism-ml/Bonsai-27B-mlx-1bit` (Qwen3.6‑27B hybrid-attention architecture,
  1.125 bits/weight), text-only (vision tower removed) → 3.92 GiB of weights.
- Engine: PrismML's fork of `mlx-swift` (1-bit kernels, vendored) + `mlx-swift-lm` 3.32.3.
- Up to 32K tokens per request (capped automatically to what fits in the memory iOS grants);
  KV cache quantised to 8-bit; prompt cache reused across requests.

## API

Base URL `http://<device-ip>:33327/v1` (the app shows it), or `http://127.0.0.1:33327/v1` from
the device itself. Bonjour hostnames work too, e.g. `http://<device-name>.local:33327/v1`.

| Method | Path | Notes |
|---|---|---|
| GET | `/v1/models` | one model, `bonsai-27b-1bit`, with `max_model_len` |
| POST | `/v1/chat/completions` | `stream` true/false, `stream_options.include_usage`, `tools`/`tool_calls`, `stop`, `max_tokens`, `temperature`, `top_p`, `top_k`, `min_p`, penalties, `seed` |
| GET | `/health` | status, effective context length, queue depth, memory, background-GPU support |

- **Thinking:** reasoning is returned separately as `reasoning_content` (message and stream
  deltas). `"reasoning_format":"none"` puts it inline as `<think>…</think>` in `content`;
  `"chat_template_kwargs":{"enable_thinking":false}` turns thinking off. Give thinking
  requests a generous `max_tokens` (default: the rest of the context).
- **Tools:** OpenAI-style `tools` in, `tool_calls` out (`finish_reason: "tool_calls"`); send
  results back as `role: "tool"` messages. Sending `reasoning_content` back on assistant
  turns keeps the prompt cache warm through agent loops.
- **Prompt cache:** the processed conversation is kept between requests. When the next request
  extends it (the normal chat / agent-loop case) only the new tokens are processed;
  `usage.prompt_tokens_details.cached_tokens` says how many were reused. Outputs are
  identical to uncached runs (verified at temperature 0).
- Requests run one at a time; concurrent requests queue.
- Optional API key (set in the app): clients send `Authorization: Bearer <key>`.
- Text only: image content parts are rejected with a 400.

```sh
curl http://<device-ip>:33327/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "bonsai-27b-1bit", "stream": true,
  "messages": [{"role": "user", "content": "Hello!"}]}'
```

## Measured performance (Release build)

| Device | Decode | Prompt processing | Notes |
|---|---|---|---|
| iPad Pro 11" M2, 8 GB | 13.6 tok/s | ~36 tok/s | 3.9 GB headroom after load → full 32K context allowed |
| Mac, M2 Max (CLI) | 35 tok/s | 160–180 tok/s | |

Prompt cache on the iPad, 2.5K-token conversation: first turn 80 s, follow-up turns 8–15 s.
PrismML quotes ~11 tok/s decode and ~111 tok/s prompt processing on iPhone 17 Pro Max; A19/A20
GPUs have matrix units the M2 lacks, so expect much faster prompt processing on iPhone 18 Pro.

Peak MLX memory ≈ 3.92 GiB weights + 0.81 GiB + ~39 KB per context token
(≈ 5.9 GiB at 32K). See `ContextBudget` in `InferenceEngine.swift`.

## iOS limitations

- **Foreground only.** iOS doesn't let background apps use the GPU, and suspends them shortly
  after they leave the screen. Watershed pauses as soon as it isn't the active app (in-flight
  requests end, new ones get a 503). Other apps on the *same device* can use it only while
  Watershed is on screen, e.g. on iPad with Split View / Stage Manager. The app and `/health`
  report whether the device supports iOS 26's background-GPU continued-processing tasks
  (`background_gpu`); so far that's reported as iPad-only.
- **No CPU fallback:** the model's linear-attention layers use a GPU-only Metal kernel.
- **iOS Simulator can't run MLX** (its virtual GPU lacks Metal features MLX needs). The app
  still runs there for UI/networking work and reports the problem. Use a device, or
  "My Mac (Designed for iPad)".
- **Free Apple ID signing** expires after 7 days; re-run from Xcode to refresh. The free
  Personal Team does grant the increased-memory-limit entitlement.

## Building

Prerequisites: Xcode 27.2+, the Metal Toolchain (`xcodebuild -downloadComponent MetalToolchain`),
XcodeGen (`brew install xcodegen`), ~20 GB free disk (each app build carries a 4 GB copy of
the model).

```sh
scripts/fetch_deps.sh          # vendor PrismML's mlx-swift fork into Vendor/
scripts/fetch_model.sh --clean # download the model, write Model/Bonsai-27B-1bit (text-only)
xcodegen generate              # create Watershed.xcodeproj
open Watershed.xcodeproj
```

The Run action builds **Release**: MLX's C++ is ~1.75× slower at decode in Debug builds.

Why `fetch_deps.sh`: the PrismML fork's `mlx-c` submodule points at a private repo, so SwiftPM
can't fetch it (and git pops password prompts). The script clones the fork and redirects that
submodule to an identical public copy.

Ways to run, fastest loop first:

1. **Mac command-line harness** — same engine and server:
   ```sh
   cd Packages/WatershedCore
   xcodebuild build -scheme watershed-cli -configuration Release -destination 'platform=macOS'
   <DerivedData>/Build/Products/Release/watershed-cli --model ../../Model/Bonsai-27B-1bit
   ```
   `--prompt "…"` / `--prompt-file F` runs one completion and prints timing and peak memory;
   also `--context N`, `--kv-bits 8|4|none`, `--prefill-step N`, `--no-prompt-cache`, `--port N`.
2. **iPhone / iPad** — select the device in Xcode and Run. First time: enable Developer Mode on
   the device, then trust the developer profile in Settings → General → VPN & Device
   Management. The first install copies ~4 GB. From the command line:
   `xcrun devicectl device install app --device <UDID> <path>/Release-iphoneos/Watershed.app`
   then `xcrun devicectl device process launch --device <UDID> com.mpesce.watershed`.
3. **iOS Simulator** — UI only (see above).

Unit tests: `cd Packages/WatershedCore && xcodebuild test -scheme WatershedCore-Package -destination 'platform=macOS'`.

## Layout

```
App/                          SwiftUI app (status screen, foreground/background handling)
Packages/WatershedCore/       engine + HTTP server (shared by app and Mac CLI)
  Sources/WatershedCore/
    InferenceEngine.swift     model loading, request queue, prompt cache, memory budget
    OpenAIServer.swift        routes, streaming (SSE), error mapping
    HTTPServer.swift          HTTP/1.1 on Network.framework
    OpenAITypes.swift         request/response Codable types
    StreamFilters.swift       <think> splitting, stop sequences
  Sources/watershed-cli/      Mac test harness
scripts/                      fetch_deps.sh, fetch_model.sh, strip_vision.py
project.yml                   XcodeGen spec
```
