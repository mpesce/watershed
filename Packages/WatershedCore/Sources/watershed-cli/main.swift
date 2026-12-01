import Foundation
import WatershedCore

// Mac test harness: runs the same engine and HTTP server as the iOS app.
//
//   watershed-cli --model Model/Bonsai-27B-1bit [--port 33327] [--context 32768]
//                 [--kv-bits 8|4|none] [--cpu] [--api-key KEY]
//   watershed-cli --model ... --prompt "Hello" [--no-think] [--max-tokens N]
//                 [--temperature T] [--then-kv-bits 8|4|none]
//
// --prompt runs one completion without starting the server and prints timing.
// --then-kv-bits switches the KV cache precision live and runs it again.

func usage() -> Never {
    print(
        """
        usage: watershed-cli --model <dir> [--port N] [--context N] [--kv-bits 8|4|none]
                             [--cpu] [--api-key KEY]
                             [--prompt TEXT | --prompt-file PATH] [--no-think] [--max-tokens N]
                             [--temperature T] [--then-kv-bits 8|4|none]
        """)
    exit(2)
}

var modelPath: String?
var port = OpenAIServer.defaultPort
var context = 32_768
var kvBits: Int? = 8
var useCPU = false
var apiKey: String?
var prompt: String?
var think = true
var maxTokens: Int?
var prefillStep = 512
var promptCaching = true
var temperature: Double?
var thenKVBits: Int??

var args = CommandLine.arguments.dropFirst().makeIterator()
while let arg = args.next() {
    switch arg {
    case "--model": modelPath = args.next()
    case "--port": port = UInt16(args.next() ?? "") ?? port
    case "--context": context = Int(args.next() ?? "") ?? context
    case "--kv-bits":
        let v = args.next() ?? ""
        kvBits = v == "none" ? nil : Int(v)
    case "--cpu": useCPU = true
    case "--api-key": apiKey = args.next()
    case "--prompt": prompt = args.next()
    case "--prompt-file":
        prompt = (try? String(contentsOfFile: args.next() ?? "", encoding: .utf8)) ?? ""
    case "--no-think": think = false
    case "--max-tokens": maxTokens = Int(args.next() ?? "")
    case "--prefill-step": prefillStep = Int(args.next() ?? "") ?? prefillStep
    case "--no-prompt-cache": promptCaching = false
    case "--temperature": temperature = Double(args.next() ?? "")
    case "--then-kv-bits":
        let v = args.next() ?? ""
        thenKVBits = .some(v == "none" ? nil : Int(v))
    default: usage()
    }
}
guard let modelPath else { usage() }

var config = EngineConfig(modelDirectory: URL(fileURLWithPath: modelPath))
config.contextLength = context
config.kvBits = kvBits
config.useCPU = useCPU
config.prefillStepSize = prefillStep
config.promptCaching = promptCaching
let engine = InferenceEngine(config: config)

@Sendable func log(_ s: String) {
    FileHandle.standardError.write(Data("[watershed] \(s)\n".utf8))
}

let loadStart = Date()
log("loading \(modelPath) on \(useCPU ? "CPU" : "GPU") ...")
await engine.load()
let state = await engine.state
guard state == .ready else {
    log("load failed: \(state)")
    exit(1)
}
log(
    String(
        format: "model ready in %.1fs, MLX active %.2f GiB", Date().timeIntervalSince(loadStart),
        Double(EngineMemory.active) / 1_073_741_824))

if let prompt {
    var request = try JSONDecoder().decode(
        ChatCompletionRequest.self,
        from: Data(#"{"messages":[]}"#.utf8))
    request.messages = [
        try JSONDecoder().decode(
            ChatMessage.self,
            from: JSONSerialization.data(withJSONObject: ["role": "user", "content": prompt]))
    ]
    request.maxTokens = maxTokens
    request.temperature = temperature
    if !think { request.chatTemplateKwargs = ["enable_thinking": .bool(false)] }

    try await complete(request)
    if let bits = thenKVBits {
        await engine.setKVBits(bits)
        log("KV cache now \(bits.map { "\($0)-bit" } ?? "fp16"), context limit \(await engine.effectiveContextLength)")
        try await complete(request)
    }
    exit(0)
}

@MainActor func complete(_ request: ChatCompletionRequest) async throws {
    var inReasoning = false
    for try await event in engine.chat(request) {
        switch event {
        case .started(let n):
            log("prompt tokens: \(n)")
        case .reasoning(let text):
            if !inReasoning {
                print("\u{1B}[2m", terminator: "")
                inReasoning = true
            }
            print(text, terminator: "")
        case .content(let text):
            if inReasoning {
                print("\u{1B}[0m\n---", terminator: "\n")
                inReasoning = false
            }
            print(text, terminator: "")
        case .toolCall(let call):
            print("\n[tool call] \(call.function.name) \(call.function.arguments)")
        case .done(let s):
            print("\u{1B}[0m")
            log(
                String(
                    format: "finish=%@ prompt=%d tok (%.1f tok/s)  completion=%d tok (%.2f tok/s)",
                    s.finishReason, s.usage.promptTokens, s.promptTokensPerSecond,
                    s.usage.completionTokens, s.tokensPerSecond)
                    + " cached=\(s.usage.cachedTokens ?? 0)")
            log(
                String(
                    format: "MLX active %.2f GiB, peak %.2f GiB",
                    Double(EngineMemory.active) / 1_073_741_824,
                    Double(EngineMemory.peak) / 1_073_741_824))
        }
    }
}

let fixedAPIKey = apiKey
let server = OpenAIServer(
    engine: engine, port: port, apiKey: { fixedAPIKey },
    onEvent: { event in
        switch event {
        case .listener(let s): log("listener: \(s)")
        case .request(let m, let p, let r, let status): log("\(r) \(m) \(p) -> \(status)")
        case .generationStarted(let n): log("generating (prompt \(n) tokens)")
        case .generationFinished(let s):
            log(
                String(
                    format: "done: %@, prompt %d tok @ %.1f tok/s, completion %d tok @ %.2f tok/s",
                    s.finishReason, s.usage.promptTokens, s.promptTokensPerSecond,
                    s.usage.completionTokens, s.tokensPerSecond)
                    + " cached=\(s.usage.cachedTokens ?? 0)")
        case .generationFailed(let e): log("generation failed: \(e)")
        }
    })
try server.start()
log("serving OpenAI API on http://0.0.0.0:\(port)/v1")

// Park the main task forever; the server runs on its own queues.
while true {
    try await Task.sleep(for: .seconds(3600))
}
