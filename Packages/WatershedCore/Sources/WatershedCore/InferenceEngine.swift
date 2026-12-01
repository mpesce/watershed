import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import Tokenizers

#if canImport(os)
    import os
#endif
#if os(iOS)
    import BackgroundTasks
#endif

public struct EngineConfig: Sendable {
    /// Directory holding config.json, model.safetensors and the tokenizer files.
    public var modelDirectory: URL
    /// Name reported by /v1/models and echoed in responses.
    public var modelID = "bonsai-27b-1bit"
    /// Ceiling on prompt + completion tokens per request. On iOS the memory
    /// budget (`capContextToMemory`) usually sets a lower limit: 26,624 on an
    /// iPhone 18 Pro with 8-bit KV, 43,008 with 4-bit. The model itself was
    /// trained to 262K.
    public var contextLength = 65_536
    /// Quantise the attention KV cache (nil = fp16). 8-bit halves the KV
    /// memory with negligible quality loss; only 16 of the 64 layers have one.
    public var kvBits: Int? = 8
    /// MLX buffer-cache ceiling. Keep small on iOS so freed buffers go back
    /// to the system instead of counting against the app's memory limit.
    public var mlxCacheLimitBytes = 64 * 1024 * 1024
    /// Run on the CPU instead of the GPU (for measurement only; much slower).
    public var useCPU = false
    /// Tokens per prefill chunk. Smaller chunks lower peak memory (attention
    /// scores scale with chunk × context) at a small cost in prefill speed:
    /// on an M2 Max, 128 vs 512 was 0–8% slower but peaked 0.6–1.3 GiB lower.
    #if os(iOS)
        public var prefillStepSize = 128
    #else
        public var prefillStepSize = 512
    #endif
    /// On iOS, cap the context to what fits in the memory iOS actually grants
    /// the app (measured after loading), so long prompts get a clean
    /// `context_length_exceeded` error instead of the app being killed.
    public var capContextToMemory = true
    /// Keep the processed prompt between requests and reuse it when the next
    /// prompt extends it (the normal case for a chat or agent loop), so only
    /// new tokens are prefilled.
    public var promptCaching = true

    public init(modelDirectory: URL) {
        self.modelDirectory = modelDirectory
    }
}

public enum EngineState: Sendable, Equatable {
    case idle
    case loading
    case ready
    case failed(String)
}

public enum EngineEvent: Sendable {
    /// The request passed validation and is about to prefill.
    case started(promptTokens: Int)
    case reasoning(String)
    case content(String)
    case toolCall(ResponseToolCall)
    case done(GenerationSummary)
}

public struct GenerationSummary: Sendable {
    public var finishReason: String
    public var usage: Usage
    public var promptSeconds: Double
    public var generationSeconds: Double

    /// Prompt tokens actually processed (excludes tokens reused from the cache).
    public var processedPromptTokens: Int { usage.promptTokens - (usage.cachedTokens ?? 0) }

    public var promptTokensPerSecond: Double {
        promptSeconds > 0 ? Double(processedPromptTokens) / promptSeconds : 0
    }
    public var tokensPerSecond: Double {
        generationSeconds > 0 ? Double(usage.completionTokens) / generationSeconds : 0
    }
}

public enum EngineError: Error, LocalizedError, Sendable {
    case notReady(EngineState)
    case paused
    case contextLengthExceeded(prompt: Int, limit: Int)
    case badRequest(String)

    public var errorDescription: String? {
        switch self {
        case .notReady(let state):
            switch state {
            case .failed(let message): return "Model failed to load: \(message)"
            default: return "Model is still loading; try again shortly."
            }
        case .paused:
            return
                "Watershed is not in the foreground. iOS does not let background apps use the GPU; bring the Watershed app to the front and retry."
        case .contextLengthExceeded(let prompt, let limit):
            return
                "This model's maximum context length is \(limit) tokens; the prompt is \(prompt) tokens."
        case .badRequest(let message):
            return message
        }
    }
}

/// Loads the model once and runs chat completions one at a time.
public actor InferenceEngine {
    public let config: EngineConfig
    public private(set) var state: EngineState = .idle
    /// Context limit actually enforced (≤ config.contextLength); see ContextBudget.
    public private(set) var effectiveContextLength: Int
    /// The app's memory limit as iOS reports it (nil on macOS / Simulator).
    public private(set) var memoryLimit: Int?
    /// MLX memory held once the model is loaded (the weights).
    public private(set) var modelBytes: Int?
    /// KV cache precision in use (starts as config.kvBits; see setKVBits).
    public private(set) var kvBits: Int?
    private var container: ModelContainer?
    private let gate = AsyncGate()
    private var paused = false
    private let promptCache = PromptCacheState()

    /// Called on state changes (from the engine's executor).
    private var onStateChange: (@Sendable (EngineState) -> Void)?

    public init(config: EngineConfig) {
        self.config = config
        self.effectiveContextLength = config.contextLength
        self.kvBits = config.kvBits
    }

    public func setStateObserver(_ observer: @escaping @Sendable (EngineState) -> Void) {
        onStateChange = observer
        observer(state)
    }

    private func setState(_ s: EngineState) {
        state = s
        onStateChange?(s)
    }

    public func load() async {
        guard state == .idle || isFailed else { return }
        setState(.loading)
        #if targetEnvironment(simulator)
            // The Simulator's virtual GPU lacks Metal features MLX relies on
            // (GPU architecture name, heap types), and MLX aborts the process.
            setState(.failed(Self.simulatorMessage))
            return
        #endif
        if config.useCPU {
            // mlx-swift-lm runs Qwen3.5's Gated DeltaNet layers through a
            // custom Metal kernel that has no CPU implementation.
            setState(
                .failed(
                    "CPU mode isn't supported for this model: its linear-attention layers use a GPU-only Metal kernel."
                ))
            return
        }
        MemoryWatermark.shared.start()
        do {
            Memory.cacheLimit = config.mlxCacheLimitBytes
            let container = try await LLMModelFactory.shared.loadContainer(
                from: config.modelDirectory, using: LocalTokenizerLoader())
            self.container = container
            applyMemoryBudget()
            setState(.ready)
        } catch {
            setState(.failed(String(describing: error)))
        }
    }

    public static let simulatorMessage =
        "The iOS Simulator has no real GPU, so MLX can't run the model here. The server and UI still work; run on an iPhone (or 'My Mac (Designed for iPad)') for inference."

    /// Uses the app's total limit and the weights' size rather than the
    /// headroom at this instant, which swings by a few hundred MB while
    /// loading buffers are still being released.
    private func applyMemoryBudget() {
        modelBytes = EngineMemory.active
        memoryLimit = EngineMemory.appLimit
        updateContextLimit()
    }

    private func updateContextLimit() {
        guard config.capContextToMemory, let memoryLimit, let modelBytes else { return }
        effectiveContextLength = min(
            config.contextLength,
            ContextBudget.maxTokens(
                limitBytes: memoryLimit, modelBytes: modelBytes,
                cacheLimitBytes: config.mlxCacheLimitBytes, kvBits: kvBits))
    }

    /// Change the KV cache precision for later requests, after any request in
    /// flight. Drops the prompt cache (its layers use the old precision) and
    /// recomputes the context limit: on an iPhone 18 Pro, 8-bit fits 26,624
    /// tokens and 4-bit 43,008.
    public func setKVBits(_ bits: Int?) async {
        guard bits != kvBits else { return }
        await gate.acquire()
        kvBits = bits
        promptCache.clear()
        updateContextLimit()
        await gate.release()
    }

    private var isFailed: Bool {
        if case .failed = state { return true }
        return false
    }

    public var queueDepth: Int {
        get async { await gate.waiting + (await gate.busy ? 1 : 0) }
    }

    /// Pause when the app leaves the foreground: in-flight generation stops
    /// at the next token and new work is refused until resumed (iOS forbids
    /// GPU use by background apps).
    public func setPaused(_ value: Bool) {
        paused = value
    }

    // MARK: - Chat completion

    public nonisolated func chat(_ request: ChatCompletionRequest) -> AsyncThrowingStream<
        EngineEvent, Error
    > {
        AsyncThrowingStream { continuation in
            let task = Task {
                await self.run(request, continuation: continuation)
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    private func run(
        _ request: ChatCompletionRequest,
        continuation: AsyncThrowingStream<EngineEvent, Error>.Continuation
    ) async {
        await gate.acquire()
        do {
            try await generate(request, continuation: continuation)
            continuation.finish()
        } catch {
            continuation.finish(throwing: error)
        }
        await gate.release()
    }

    private func generate(
        _ request: ChatCompletionRequest,
        continuation: AsyncThrowingStream<EngineEvent, Error>.Continuation
    ) async throws {
        if paused { throw EngineError.paused }
        guard state == .ready, let container else { throw EngineError.notReady(state) }
        try Task.checkCancellation()

        let prepared = try PreparedChat(request)
        let userInput = UserInput(
            messages: prepared.messages, tools: prepared.tools,
            additionalContext: prepared.templateContext)
        let input = try await container.prepare(input: userInput)

        let promptTokens = input.text.tokens.size
        let limit = effectiveContextLength
        guard promptTokens < limit else {
            throw EngineError.contextLengthExceeded(prompt: promptTokens, limit: limit)
        }
        let remaining = limit - promptTokens
        let maxTokens = min(request.maxCompletionTokens ?? request.maxTokens ?? remaining, remaining)

        let thinking = prepared.thinkingEnabled
        // Sampling defaults from the Bonsai-27B model card (thinking mode) and
        // Qwen's recommendations for non-thinking mode.
        let parameters = GenerateParameters(
            maxTokens: maxTokens,
            kvBits: kvBits,
            kvGroupSize: 64,
            temperature: Float(request.temperature ?? 0.7),
            topP: Float(request.topP ?? (thinking ? 0.95 : 0.8)),
            topK: request.topK ?? 20,
            minP: Float(request.minP ?? 0),
            repetitionPenalty: request.repetitionPenalty.map(Float.init),
            presencePenalty: request.presencePenalty.map(Float.init),
            frequencyPenalty: request.frequencyPenalty.map(Float.init),
            prefill: PrefillParameters(stepSize: config.prefillStepSize),
            seed: request.seed
        )

        let inlineReasoning = request.reasoningFormat?.lowercased() == "none"
        var splitter = ReasoningSplitter(startsInReasoning: thinking && !inlineReasoning)
        var stopper = StopSequenceMatcher(request.stop?.values ?? [])
        var sawToolCall = false
        var hitStopSequence = false
        var info: GenerateCompletionInfo?
        let started = Date()

        continuation.yield(.started(promptTokens: promptTokens))
        if inlineReasoning && thinking {
            continuation.yield(.content("<think>\n"))
        }

        func emit(_ pieces: [ReasoningSplitter.Piece]) {
            for piece in pieces where !hitStopSequence {
                switch piece {
                case .reasoning(let text):
                    continuation.yield(.reasoning(text))
                case .content(let text):
                    let (safe, stopped) = stopper.feed(text)
                    if !safe.isEmpty { continuation.yield(.content(safe)) }
                    if stopped { hitStopSequence = true }
                }
            }
        }

        let allTokens = input.text.tokens.asArray(Int.self)
        // Per-request high-water marks, reported by /health.
        Memory.peakMemory = 0
        MemoryWatermark.shared.reset()
        let prefillStarted = Date()
        let tools = prepared.tools
        let (stream, cachedTokens) =
            config.useCPU
            ? try await Device.withDefaultDevice(.cpu) { @Sendable in
                // Task-local: the generation task started inside inherits it.
                try await startGeneration(
                    container: container, tokens: allTokens, parameters: parameters, tools: tools)
            }
            : try await startGeneration(
                container: container, tokens: allTokens, parameters: parameters, tools: tools)
        let ownPrefillSeconds = Date().timeIntervalSince(prefillStarted)
        var completedNormally = false
        defer {
            // A generation that was cut short may still be touching the cache
            // objects from its own task; never hand those to the next request.
            if !completedNormally { promptCache.invalidate() }
        }
        for await generation in stream {
            if Task.isCancelled || paused { break }
            switch generation {
            case .chunk(let text):
                emit(splitter.feed(text))
            case .toolCall(let call):
                sawToolCall = true
                continuation.yield(.toolCall(ResponseToolCall(call)))
            case .rejectedToolCall(let rejected):
                // Malformed tool call: surface the raw text rather than drop it.
                emit(splitter.feed(rejected.rawTextPreview))
            case .info(let completion):
                info = completion
                completedNormally = true
            }
            if hitStopSequence { break }
        }
        if !hitStopSequence {
            emit(splitter.finish())
            let tail = stopper.finish()
            if !tail.isEmpty { continuation.yield(.content(tail)) }
        }
        if paused { throw EngineError.paused }
        try Task.checkCancellation()

        let completionTokens = info?.generationTokenCount ?? 0
        let finishReason: String
        if sawToolCall {
            finishReason = "tool_calls"
        } else if hitStopSequence {
            finishReason = "stop"
        } else if info?.stopReason == .length {
            finishReason = "length"
        } else {
            finishReason = "stop"
        }
        continuation.yield(
            .done(
                GenerationSummary(
                    finishReason: finishReason,
                    usage: Usage(
                        promptTokens: promptTokens, completionTokens: completionTokens,
                        cachedTokens: config.promptCaching ? cachedTokens : nil),
                    promptSeconds: ownPrefillSeconds + (info?.promptTime ?? 0),
                    generationSeconds: info?.generateTime ?? Date().timeIntervalSince(started))))
    }
}

// MARK: - Prompt cache

extension InferenceEngine {
    /// Prefill (reusing the cached prefix when possible) and start decoding.
    /// Returns the token stream and how many prompt tokens came from the cache.
    ///
    /// The cache is kept up to the start of the final `<|im_start|>` (the
    /// generation prompt), because everything before it is re-rendered
    /// identically by the chat template on the next turn. Attention layers
    /// are trimmed back to that point afterwards; the linear-attention
    /// (Gated DeltaNet) layers can't be rewound, so their small fixed-size
    /// state is snapshotted there instead.
    fileprivate nonisolated func startGeneration(
        container: ModelContainer, tokens: [Int], parameters: GenerateParameters,
        tools: [[String: any Sendable]]?
    ) async throws -> (AsyncStream<Generation>, Int) {
        let useCache = config.promptCaching
        let kvBits = parameters.kvBits
        let stepSize = config.prefillStepSize
        let box = promptCache
        return try await container.perform { context in
            guard useCache else {
                let stream = try MLXLMCommon.generate(
                    input: LMInput(tokens: MLXArray(tokens)), parameters: parameters,
                    context: context, tools: tools)
                return (stream, 0)
            }
            let model = context.model
            let split =
                context.tokenizer.convertTokenToId("<|im_start|>").flatMap { tokens.lastIndex(of: $0) }
                ?? tokens.count - 1

            var cache: [KVCache]
            var start = 0
            if let restored = box.restore(for: tokens, upTo: split) {
                cache = restored
                start = box.tokens.count
            } else {
                // Release the previous conversation's cache before allocating a
                // new one, so the two never coexist (the memory budget assumes one).
                box.clear()
                cache = try model.newCache(parameters: nil).map { layer in
                    // Quantise up front so the same objects persist through
                    // generation (the iterator would otherwise swap them).
                    if let kvBits, layer is KVCacheSimple {
                        return QuantizedKVCache(groupSize: 64, bits: kvBits)
                    }
                    return layer
                }
            }
            box.invalidate()

            if split > start {
                let text = LMInput.Text(tokens: MLXArray(Array(tokens[start ..< split])))
                switch try model.prepare(
                    LMInput(text: text), cache: cache, state: nil,
                    prefill: PrefillParameters(stepSize: stepSize))
                {
                case .tokens(let rest):
                    if rest.tokens.size > 0 {
                        _ = model(rest[text: .newAxis], cache: cache, state: nil)
                    }
                    eval(cache)
                case .logits:
                    eval(cache)
                }
            }
            box.store(tokens: Array(tokens[0 ..< split]), cache: cache)

            var parameters = parameters
            parameters.kvBits = nil  // caches are already quantised
            let stream = try MLXLMCommon.generate(
                input: LMInput(tokens: MLXArray(Array(tokens[split...]))), cache: cache,
                parameters: parameters, context: context, tools: tools)
            return (stream, start)
        }
    }
}

/// The most recent conversation's cache. Only touched while the engine's
/// request gate is held, so access is serialised.
final class PromptCacheState: @unchecked Sendable {
    private(set) var tokens: [Int] = []
    private var layers: [KVCache] = []
    private var snapshots: [Int: KVCache] = [:]
    private var valid = false

    func invalidate() {
        valid = false
    }

    func clear() {
        valid = false
        tokens = []
        layers = []
        snapshots = [:]
        MLX.Memory.clearCache()
    }

    func store(tokens: [Int], cache: [KVCache]) {
        self.tokens = tokens
        layers = cache
        snapshots = [:]
        for (i, layer) in cache.enumerated() where !layer.isTrimmable {
            snapshots[i] = layer.copy()
        }
        valid = true
    }

    /// The cache rewound to `tokens`, if `prompt[0..<limit]` starts with them.
    func restore(for prompt: [Int], upTo limit: Int) -> [KVCache]? {
        guard valid, !tokens.isEmpty, tokens.count <= limit,
            prompt.count >= tokens.count, Array(prompt[0 ..< tokens.count]) == tokens
        else { return nil }
        var cache = layers
        for (i, layer) in cache.enumerated() {
            if let snapshot = snapshots[i] {
                cache[i] = snapshot.copy()
            } else {
                let excess = layer.offset - tokens.count
                if excess > 0, layer.trim(excess) != excess { return nil }
            }
        }
        return cache
    }
}

// MARK: - Request → chat template input

/// Converts OpenAI messages into the dictionaries the Qwen chat template expects.
struct PreparedChat {
    var messages: [[String: any Sendable]]
    var tools: [[String: any Sendable]]?
    var templateContext: [String: any Sendable]?
    var thinkingEnabled: Bool

    init(_ request: ChatCompletionRequest) throws {
        guard !request.messages.isEmpty else {
            throw EngineError.badRequest("`messages` must not be empty")
        }
        messages = try request.messages.map(Self.convert)

        let toolChoiceNone = request.toolChoice?.stringValue == "none"
        if let tools = request.tools, !tools.isEmpty, !toolChoiceNone {
            self.tools = tools.compactMap { $0.templateValue as? [String: any Sendable] }
        } else {
            self.tools = nil
        }

        var context: [String: any Sendable] = [:]
        for (key, value) in request.chatTemplateKwargs ?? [:] where value != .null {
            context[key] = value.templateValue
        }
        templateContext = context.isEmpty ? nil : context
        thinkingEnabled = request.chatTemplateKwargs?["enable_thinking"]?.boolValue ?? true
    }

    static func convert(_ message: ChatMessage) throws -> [String: any Sendable] {
        let role = message.role == "developer" ? "system" : message.role
        guard ["system", "user", "assistant", "tool"].contains(role) else {
            throw EngineError.badRequest("Unsupported message role '\(message.role)'")
        }
        var out: [String: any Sendable] = ["role": role, "content": try text(of: message.content)]
        if let reasoning = message.reasoningContent, role == "assistant" {
            out["reasoning_content"] = reasoning
        }
        if let calls = message.toolCalls, !calls.isEmpty {
            out["tool_calls"] = calls.map { call -> [String: any Sendable] in
                var arguments: [String: any Sendable] = [:]
                switch call.function.arguments {
                case .string(let s)?:
                    if let parsed = JSON.parse(s)?.templateValue as? [String: any Sendable] {
                        arguments = parsed
                    }
                case .object?:
                    arguments = call.function.arguments?.templateValue as? [String: any Sendable] ?? [:]
                default:
                    break
                }
                return [
                    "type": "function",
                    "function": ["name": call.function.name, "arguments": arguments] as [String: any Sendable],
                ]
            }
        }
        return out
    }

    static func text(of content: MessageContent?) throws -> String {
        switch content {
        case nil:
            return ""
        case .text(let s):
            return s
        case .parts(let parts):
            var texts: [String] = []
            for part in parts {
                switch part.type {
                case "text", "input_text":
                    texts.append(part.text ?? "")
                default:
                    throw EngineError.badRequest(
                        "Content type '\(part.type)' is not supported; this server is text-only.")
                }
            }
            return texts.joined(separator: "\n")
        }
    }
}

extension ResponseToolCall {
    init(_ call: ToolCall) {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        let arguments =
            (try? encoder.encode(call.function.arguments)).map { String(decoding: $0, as: UTF8.self) }
            ?? "{}"
        self.init(
            index: nil,
            id: call.id ?? "call_" + UUID().uuidString.replacingOccurrences(of: "-", with: "").prefix(24).lowercased(),
            function: .init(name: call.function.name, arguments: arguments))
    }
}

// MARK: - Tokenizer bridge (swift-transformers → MLXLMCommon)

struct LocalTokenizerLoader: MLXLMCommon.TokenizerLoader {
    func load(from directory: URL) async throws -> any MLXLMCommon.Tokenizer {
        let upstream = try await Tokenizers.AutoTokenizer.from(modelFolder: directory)
        return TokenizerBridge(upstream: upstream)
    }
}

struct TokenizerBridge: MLXLMCommon.Tokenizer {
    let upstream: any Tokenizers.Tokenizer

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        upstream.encode(text: text, addSpecialTokens: addSpecialTokens)
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        upstream.decode(tokens: tokenIds, skipSpecialTokens: skipSpecialTokens)
    }

    func convertTokenToId(_ token: String) -> Int? { upstream.convertTokenToId(token) }
    func convertIdToToken(_ id: Int) -> String? { upstream.convertIdToToken(id) }

    var bosToken: String? { upstream.bosToken }
    var eosToken: String? { upstream.eosToken }
    var unknownToken: String? { upstream.unknownToken }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        do {
            return try upstream.applyChatTemplate(
                messages: messages, tools: tools, additionalContext: additionalContext)
        } catch Tokenizers.TokenizerError.missingChatTemplate {
            throw MLXLMCommon.TokenizerError.missingChatTemplate
        }
    }
}

// MARK: - FIFO single-slot lock

actor AsyncGate {
    private(set) var busy = false
    private var waiters: [CheckedContinuation<Void, Never>] = []

    var waiting: Int { waiters.count }

    func acquire() async {
        if !busy {
            busy = true
            return
        }
        await withCheckedContinuation { waiters.append($0) }
    }

    func release() {
        if waiters.isEmpty {
            busy = false
        } else {
            waiters.removeFirst().resume()
        }
    }
}

// MARK: - Memory

/// How many context tokens fit in the memory iOS grants the app.
///
/// Calibrated on an iPhone 18 Pro (6 GiB app limit; Bonsai-27B 1-bit, 8-bit
/// KV cache, 128-token prefill chunks, prompt cache on). Peak footprint
/// sampled every 50 ms during a request, prompt sizes 2K–25K tokens:
/// - 256 MiB MLX cache: weights + 832 MiB + 41.2 KiB/token (fit within 0.03 GiB)
/// - 64 MiB MLX cache: 0.09–0.14 GiB lower; weights + 730–760 MiB + 41.2 KiB/token
///   (27.2K tokens peaked at 5.67 and 5.73 GiB in two runs; 4-bit KV: 5.29)
/// - 4-bit KV, 64 MiB cache: 32.3K tokens peaked at 5.47 GiB, 41.9K at 5.75 GiB
///   (0.04 GiB above this model's prediction, well inside `safetyBytes`)
/// `fixedOverheadBytes + cacheLimitBytes` covers both; samples can miss
/// short spikes, which `safetyBytes` absorbs.
public enum ContextBudget {
    /// Peak footprint beyond the weights and the MLX buffer cache: app and
    /// Metal overhead, prefill working set, the prompt cache's snapshot of
    /// the linear-attention state.
    public static let fixedOverheadBytes = 704 << 20
    /// Key/value elements stored per token: 16 full-attention layers ×
    /// (keys + values) × 4 KV heads × 256 dims. (The 48 Gated DeltaNet
    /// layers have a fixed-size state instead.)
    public static let kvElementsPerToken = 16 * 2 * 4 * 256
    /// Per-token working memory besides the KV cache (prefill attention
    /// scores, grows with context): 41.2 KiB measured − 34 KiB of 8-bit KV.
    public static let workingBytesPerToken = 8 << 10
    /// Margin for measurement error and allocation spikes between samples.
    public static let safetyBytes = 256 << 20
    public static let minimumTokens = 1024

    /// Bytes per context token for a KV cache quantised to `kvBits`
    /// (nil = fp16), including MLX's per-group (64) fp16 scale and bias.
    public static func bytesPerToken(kvBits: Int?) -> Int {
        let kvBytes =
            kvBits.map { kvElementsPerToken * $0 / 8 + kvElementsPerToken / 64 * 4 }
            ?? kvElementsPerToken * 2
        return kvBytes + workingBytesPerToken
    }

    /// - Parameters:
    ///   - limitBytes: the app's memory limit (footprint + available).
    ///   - modelBytes: MLX memory in use after loading (the weights).
    public static func maxTokens(
        limitBytes: Int, modelBytes: Int, cacheLimitBytes: Int, kvBits: Int?
    ) -> Int {
        let usable =
            limitBytes - modelBytes - fixedOverheadBytes - cacheLimitBytes - safetyBytes
        guard usable > 0 else { return minimumTokens }
        return max(minimumTokens, usable / bytesPerToken(kvBits: kvBits) / 1024 * 1024)
    }
}

public enum DeviceCapabilities {
    public static var thermalState: String {
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: "nominal"
        case .fair: "fair"
        case .serious: "serious"
        case .critical: "critical"
        @unknown default: "unknown"
        }
    }

    /// Whether iOS will grant GPU time to a backgrounded app via a continued
    /// processing task (iOS 26+). nil where the question doesn't apply.
    /// Reported as unavailable on iPhones so far; worth checking per device.
    public static var backgroundGPU: Bool? {
        #if os(iOS) && !targetEnvironment(simulator)
            if #available(iOS 26.0, *) {
                return BGTaskScheduler.supportedResources.contains(.gpu)
            }
            return false
        #else
            return nil
        #endif
    }
}

public enum EngineMemory {
    /// Bytes this process can still allocate before iOS terminates it
    /// (`os_proc_available_memory`). nil on macOS and in the Simulator.
    public static var appAvailable: Int? {
        #if os(iOS) && !targetEnvironment(simulator)
            let value = Int(os_proc_available_memory())
            return value > 0 ? value : nil
        #else
            return nil
        #endif
    }

    /// Bytes currently held by MLX arrays (weights, KV cache, activations).
    public static var active: Int {
        #if targetEnvironment(simulator)
            return 0  // touching MLX's Metal allocator aborts in the Simulator
        #else
            return Memory.activeMemory
        #endif
    }
    /// High-water mark of `active` since the latest request started (or
    /// since launch, before the first request).
    public static var peak: Int {
        #if targetEnvironment(simulator)
            return 0
        #else
            return Memory.peakMemory
        #endif
    }

    /// The app's physical footprint: what iOS compares against its memory
    /// limit (MLX's Metal buffers and buffer cache included).
    public static var footprint: Int? {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(
            MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
        let result = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        return result == KERN_SUCCESS ? Int(info.phys_footprint) : nil
    }

    /// The app's total memory limit (footprint + available): fixed per
    /// device, e.g. exactly 6 GiB on an iPhone 18 Pro with the
    /// increased-memory-limit entitlement. nil on macOS and in the Simulator.
    public static var appLimit: Int? {
        guard let available = appAvailable, let footprint else { return nil }
        return available + footprint
    }
}

/// Samples the footprint and remaining allowance every 50 ms, so the worst
/// point of a request (usually mid-prefill) is visible afterwards in /health.
public final class MemoryWatermark: @unchecked Sendable {
    public static let shared = MemoryWatermark()

    private let lock = NSLock()
    private var peakFootprint = 0
    private var minAvailable = Int.max
    private var timer: DispatchSourceTimer?

    public func start() {
        lock.withLock {
            guard timer == nil else { return }
            let timer = DispatchSource.makeTimerSource(queue: .global(qos: .utility))
            timer.schedule(deadline: .now(), repeating: .milliseconds(50), leeway: .milliseconds(10))
            timer.setEventHandler { [weak self] in self?.sample() }
            timer.resume()
            self.timer = timer
        }
    }

    public func reset() {
        lock.withLock {
            peakFootprint = 0
            minAvailable = .max
        }
        sample()
    }

    private func sample() {
        let footprint = EngineMemory.footprint ?? 0
        let available = EngineMemory.appAvailable
        lock.withLock {
            peakFootprint = max(peakFootprint, footprint)
            if let available { minAvailable = min(minAvailable, available) }
        }
    }

    public var peakFootprintBytes: Int { lock.withLock { peakFootprint } }
    public var minAvailableBytes: Int? {
        lock.withLock { minAvailable == .max ? nil : minAvailable }
    }
}
