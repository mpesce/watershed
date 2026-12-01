# Watershed

An iPhone/iPad app that runs **PrismML Bonsai‑27B (1‑bit)** on-device with MLX and serves it as
an **OpenAI-compatible API on port 33327**. The model is bundled inside the app; nothing is
downloaded at runtime.

- Model: `prism-ml/Bonsai-27B-mlx-1bit` (Qwen3.6‑27B hybrid-attention architecture,
  1.125 bits/weight), text-only (vision tower removed) → 3.92 GiB of weights.
- Engine: PrismML's fork of `mlx-swift` (1-bit kernels, vendored) + `mlx-swift-lm` 3.32.3.
- Context sized automatically to what fits in the memory iOS grants (ceiling 64K; the model
  was trained to 262K): on iPhone 18 Pro 26,624 tokens with the default 8-bit KV cache, or
  43,008 with the app's "Longer context (4-bit KV cache)" setting. Prompt cache
  reused across requests.

## API

Base URL `http://<device-ip>:33327/v1` (the app shows it), or `http://127.0.0.1:33327/v1` from
the device itself. Bonjour hostnames work too, e.g. `http://<device-name>.local:33327/v1`.

| Method | Path | Notes |
|---|---|---|
| GET | `/v1/models` | one model, `bonsai-27b-1bit`, with `max_model_len` |
| POST | `/v1/chat/completions` | `stream` true/false, `stream_options.include_usage`, `tools`/`tool_calls`, `stop`, `max_tokens`, `temperature`, `top_p`, `top_k`, `min_p`, penalties, `seed` |
| GET | `/health` | status, effective context length, queue depth, memory (limit, footprint, last request's peak), thermal state, background-GPU support |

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
| iPhone 18 Pro | ~20 tok/s | 140–155 tok/s up to 4K, 80–100 tok/s at 8–25K | 6 GiB app limit → 26,624 tokens (8-bit KV) / 43,008 (4-bit) |
| iPad Pro 11" M2, 8 GB | 13.6 tok/s | ~36 tok/s | tested to 32K (8-bit KV) |
| Mac, M2 Max (CLI) | 35 tok/s | 160–180 tok/s | |

Phone speeds are with the phone cool (thermal state "nominal"/"fair"). Under sustained load
(while charging) the iPhone reached "serious" within a few minutes, and then decode drops to
10–12 tok/s and prompt processing to ~85 tok/s; `/health` reports `thermal_state`. The MLX
buffer cache size (64 vs 256 MB) made no measurable speed difference. A 25K-token prompt takes about 5 minutes to process the first time; the
prompt cache makes follow-up turns cheap (iPad, 2.5K-token conversation: first turn 80 s,
follow-ups 8–15 s).

Memory, measured on the iPhone (8-bit KV cache): peak footprint ≈ 3.92 GiB of weights
+ ~0.7–0.8 GiB + 41 KiB per context token, linear from 2K to 25K tokens. iOS's per-app limit
is 6 GiB there even with the increased-memory-limit entitlement. See `ContextBudget` in
`InferenceEngine.swift`.

**8-bit vs 4-bit KV cache** (iPhone 18 Pro, 27.2K-token prompt with three facts planted at
10%, 50% and 85% depth): both recalled all three exactly, at the same speed; peak footprint
5.73 GiB (8-bit) vs 5.29 GiB (4-bit). 4-bit also recalled all three at 32.3K tokens (peak
5.47 GiB) and at 41.9K tokens (peak 5.75 GiB of the 6 GiB limit; 8 minutes to process the
prompt, phone cool). 8-bit stays the default as the more precise option; the in-app toggle
switches live (the prompt cache is dropped and the context limit recomputed).

## iOS limitations

- **Foreground only.** iOS doesn't let background apps use the GPU, and suspends them shortly
  after they leave the screen. Watershed pauses as soon as it isn't the active app (in-flight
  requests end, new ones get a 503). Other apps on the *same device* can use it only while
  Watershed is on screen, e.g. on iPad with Split View / Stage Manager. The app and `/health`
  report whether the device supports iOS 26's background-GPU continued-processing tasks
  (`background_gpu`): false on both the iPhone 18 Pro and the M2 iPad Pro tested.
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
   also `--context N`, `--kv-bits 8|4|none`, `--prefill-step N`, `--no-prompt-cache`, `--port N`,
   `--temperature T`, and `--then-kv-bits B` (switch KV precision live and run the prompt again).
2. **iPhone / iPad** — select the device in Xcode and Run. First time: enable Developer Mode on
   the device, then trust the developer profile in Settings → General → VPN & Device
   Management. The first install copies ~4 GB. From the command line:
   `xcrun devicectl device install app --device <UDID> <path>/Release-iphoneos/Watershed.app`
   then `xcrun devicectl device process launch --device <UDID> com.mpesce.watershed`.
   Launch arguments override engine settings for that launch, e.g.
   `… process launch --device <UDID> -- com.mpesce.watershed -kvBits 4 -mlxCacheMB 64`
   (also `-contextLength N`, `-capContext NO`, `-prefillStep N`, `-promptCache NO`).
3. **iOS Simulator** — UI only (see above).

Unit tests: `cd Packages/WatershedCore && xcodebuild test -scheme WatershedCore-Package -destination 'platform=macOS'`.

## TestFlight

Not yet uploaded. What's in place, and what's still needed:

- **Done in the project:** app icon (`App/Assets.xcassets`, a placeholder wave drawn by
  `scripts/make_icon.swift`), privacy manifest (`App/PrivacyInfo.xcprivacy`: no tracking, no
  data collected; declares the UserDefaults, system-uptime and disk-space APIs found in the
  binary), `ITSAppUsesNonExemptEncryption = NO` (plain HTTP, no export-compliance questions).
- **Needed:** a paid Apple Developer Program team (the free Personal Team can't upload), and an
  app record in App Store Connect for `com.mpesce.watershed` (the store name must be unique; the
  home-screen name can stay "Watershed"). The increased-memory-limit capability is registered
  on the App ID by automatic signing; without it the model can't load.
- **Upload:** `TEAM_ID=<team> scripts/testflight.sh` archives a Release build with a timestamp
  build number and uploads it, signing in through Xcode's account or an App Store Connect API
  key (`ASC_KEY_ID`, `ASC_ISSUER_ID`). `--validate` exports an .ipa and validates it without
  uploading. Or use Xcode: Product → Archive → Distribute App.
- **Size risk:** the app is 4.27 GB (3.98 GiB), almost all model. App Store Connect's limit is
  "4 GB" uncompressed: under it if that means GiB, over it if decimal. If the upload is
  rejected, the fallback is shipping the model as an Apple-hosted Background Assets pack
  (downloaded by the App Store at install time; iOS 26+).
- Internal testers (up to 100 App Store Connect users) need no review; external testers need
  Beta App Review. Builds expire after 90 days.

## Layout

```
App/                          SwiftUI app (status screen, foreground/background handling),
                              app icon, privacy manifest
Packages/WatershedCore/       engine + HTTP server (shared by app and Mac CLI)
  Sources/WatershedCore/
    InferenceEngine.swift     model loading, request queue, prompt cache, memory budget
    OpenAIServer.swift        routes, streaming (SSE), error mapping
    HTTPServer.swift          HTTP/1.1 on Network.framework
    OpenAITypes.swift         request/response Codable types
    StreamFilters.swift       <think> splitting, stop sequences
  Sources/watershed-cli/      Mac test harness
scripts/                      fetch_deps.sh, fetch_model.sh, strip_vision.py,
                              make_icon.swift, testflight.sh
project.yml                   XcodeGen spec
```
