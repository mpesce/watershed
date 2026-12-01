import Foundation
import Observation
import UIKit
import WatershedCore
import os

@MainActor
@Observable
final class AppModel {
    enum ModelStatus: Equatable {
        case loading
        case ready
        case failed(String)
    }

    struct LogLine: Identifiable {
        let id = UUID()
        let time = Date()
        let text: String
    }

    private(set) var modelStatus: ModelStatus = .loading
    private(set) var listenerStatus = "starting"
    private(set) var addresses: [NetworkAddress] = []
    private(set) var requestsServed = 0
    private(set) var generating: Int?  // prompt tokens of in-flight generation
    private(set) var lastSummary: GenerationSummary?
    private(set) var log: [LogLine] = []
    private(set) var availableMemory: Int = 0
    private(set) var mlxActiveMemory: Int = 0
    private(set) var mlxPeakMemory: Int = 0
    private(set) var loadSeconds: Double?
    private(set) var paused = false
    /// Context limit after the memory check (nil until the model loads).
    private(set) var effectiveContext: Int?

    var keepScreenAwake: Bool {
        didSet {
            UserDefaults.standard.set(keepScreenAwake, forKey: "keepScreenAwake")
            UIApplication.shared.isIdleTimerDisabled = keepScreenAwake
        }
    }

    var apiKey: String {
        didSet { apiKeyBox.set(apiKey) }
    }

    /// 4-bit KV cache: fits the full 32K context on an iPhone (8-bit fits
    /// ~27K) at a small cost in precision and long-prompt speed. Persisted
    /// under "kvBits", which makeEngineConfig reads at the next launch.
    var fourBitKV: Bool {
        didSet {
            guard fourBitKV != oldValue else { return }
            let bits = fourBitKV ? 4 : 8
            UserDefaults.standard.set(bits, forKey: "kvBits")
            kvBits = bits
            let engine = self.engine
            Task {
                await engine.setKVBits(bits)
                let context = await engine.effectiveContextLength
                effectiveContext = context
                append("KV cache now \(bits)-bit → context limit \(context) tokens")
            }
        }
    }
    private(set) var kvBits: Int?

    let port = OpenAIServer.defaultPort
    let engineConfig: EngineConfig
    private let engine: InferenceEngine
    private var server: OpenAIServer?
    private let apiKeyBox = LockedString()
    private var memoryTimer: Timer?

    init() {
        let modelURL =
            Bundle.main.url(forResource: "Bonsai-27B-1bit", withExtension: nil)
            ?? Bundle.main.bundleURL.appending(path: "Bonsai-27B-1bit")
        engineConfig = Self.makeEngineConfig(modelDirectory: modelURL)
        engine = InferenceEngine(config: engineConfig)

        keepScreenAwake = UserDefaults.standard.object(forKey: "keepScreenAwake") as? Bool ?? true
        apiKey = UserDefaults.standard.string(forKey: "apiKey") ?? ""
        fourBitKV = engineConfig.kvBits == 4
        kvBits = engineConfig.kvBits
        apiKeyBox.set(apiKey)
    }

    /// Engine settings, with optional launch-argument overrides for testing,
    /// e.g. `-capContext NO -kvBits 4 -contextLength 16384 -mlxCacheMB 64`
    /// (pass after the bundle id to `xcrun devicectl device process launch`,
    /// or in the Xcode scheme's Arguments). They last for that launch only.
    private static func makeEngineConfig(modelDirectory: URL) -> EngineConfig {
        var config = EngineConfig(modelDirectory: modelDirectory)
        let defaults = UserDefaults.standard
        func has(_ key: String) -> Bool { defaults.object(forKey: key) != nil }
        if has("capContext") { config.capContextToMemory = defaults.bool(forKey: "capContext") }
        if has("contextLength") { config.contextLength = defaults.integer(forKey: "contextLength") }
        if has("kvBits") {
            let bits = defaults.integer(forKey: "kvBits")
            config.kvBits = bits == 0 ? nil : bits
        }
        if has("mlxCacheMB") { config.mlxCacheLimitBytes = defaults.integer(forKey: "mlxCacheMB") << 20 }
        if has("prefillStep") { config.prefillStepSize = defaults.integer(forKey: "prefillStep") }
        if has("promptCache") { config.promptCaching = defaults.bool(forKey: "promptCache") }
        return config
    }

    func start() {
        guard server == nil else { return }
        UIApplication.shared.isIdleTimerDisabled = keepScreenAwake
        refreshAddresses()
        refreshMemory()
        if availableMemory > 0 {
            append("App memory headroom at launch: \(Self.format(bytes: availableMemory))")
        }
        if let gpu = DeviceCapabilities.backgroundGPU {
            append("Background GPU (continued processing): \(gpu ? "supported" : "not supported") on this device")
        }

        let apiKeyBox = self.apiKeyBox
        let server = OpenAIServer(
            engine: engine, port: port,
            apiKey: { apiKeyBox.get() },
            onEvent: { [weak self] event in
                Task { @MainActor in self?.handle(event) }
            })
        self.server = server
        do {
            try server.start()
        } catch {
            listenerStatus = "failed: \(error.localizedDescription)"
            append("Server failed to start: \(error.localizedDescription)")
        }

        memoryTimer = Timer.scheduledTimer(withTimeInterval: 2, repeats: true) { [weak self] _ in
            Task { @MainActor in self?.refreshMemory() }
        }

        Task {
            await engine.setStateObserver { [weak self] state in
                Task { @MainActor in self?.engineStateChanged(state) }
            }
            let started = Date()
            append("Loading model…")
            await engine.load()
            loadSeconds = Date().timeIntervalSince(started)
        }
    }

    func persistAPIKey() {
        UserDefaults.standard.set(apiKey, forKey: "apiKey")
    }

    /// Called on scene-phase changes. iOS does not let background apps use the
    /// GPU, so generation stops as soon as we stop being the active app.
    func setForeground(_ foreground: Bool) {
        guard paused == foreground else { return }
        paused = !foreground
        Task { await engine.setPaused(!foreground) }
        if foreground {
            refreshAddresses()
            UIApplication.shared.isIdleTimerDisabled = keepScreenAwake
        }
        append(foreground ? "Foreground: serving" : "Left foreground: paused (no GPU in background)")
    }

    func refreshAddresses() {
        addresses = NetworkAddress.current()
    }

    private func engineStateChanged(_ state: EngineState) {
        switch state {
        case .idle, .loading:
            modelStatus = .loading
        case .ready:
            modelStatus = .ready
            refreshMemory()
            append(
                "Model ready"
                    + (loadSeconds.map { String(format: " in %.1fs", $0) } ?? "")
                    + ", MLX memory \(Self.format(bytes: mlxActiveMemory))")
            Task {
                let context = await engine.effectiveContextLength
                let limit = await engine.memoryLimit
                effectiveContext = context
                if let limit {
                    append(
                        "App memory limit \(Self.format(bytes: limit)) → context limit \(context) tokens")
                }
            }
        case .failed(let message):
            modelStatus = .failed(message)
            append("Model failed to load: \(message)")
        }
    }

    private func handle(_ event: ServerEvent) {
        switch event {
        case .listener(let state):
            switch state {
            case .listening: listenerStatus = "listening"
            case .starting: listenerStatus = "starting"
            case .stopped: listenerStatus = "stopped"
            case .failed(let message): listenerStatus = "failed: \(message)"
            }
        case .request(let method, let path, let remote, let status):
            if path != "/health" { requestsServed += 1 }
            append("\(remote) \(method) \(path) → \(status)")
        case .generationStarted(let promptTokens):
            generating = promptTokens
        case .generationFinished(let summary):
            generating = nil
            lastSummary = summary
            refreshMemory()
            append(
                String(
                    format: "%d prompt tok @ %.0f/s, %d generated @ %.1f/s (%@)",
                    summary.usage.promptTokens, summary.promptTokensPerSecond,
                    summary.usage.completionTokens, summary.tokensPerSecond, summary.finishReason))
        case .generationFailed(let message):
            generating = nil
            append("Generation failed: \(message)")
        }
    }

    private func refreshMemory() {
        availableMemory = Int(os_proc_available_memory())
        mlxActiveMemory = EngineMemory.active
        mlxPeakMemory = EngineMemory.peak
    }

    private func append(_ text: String) {
        log.append(LogLine(text: text))
        if log.count > 200 { log.removeFirst(log.count - 200) }
    }

    static func format(bytes: Int) -> String {
        ByteCountFormatter.string(fromByteCount: Int64(bytes), countStyle: .memory)
    }
}

/// Thread-safe string for the API key, read from the server's queues.
final class LockedString: @unchecked Sendable {
    private let lock = NSLock()
    private var value = ""
    func get() -> String { lock.withLock { value } }
    func set(_ v: String) { lock.withLock { value = v } }
}

struct NetworkAddress: Identifiable, Hashable {
    var id: String { interface + address }
    let interface: String
    let address: String

    var label: String {
        switch interface {
        case "en0": "Wi-Fi"
        case "lo0": "This device"
        case let i where i.hasPrefix("bridge"): "Personal Hotspot"
        case let i where i.hasPrefix("en"): "Ethernet (\(i))"
        default: interface
        }
    }

    /// IPv4 addresses of interfaces that are up, Wi-Fi first, loopback last.
    static func current() -> [NetworkAddress] {
        var result: [NetworkAddress] = []
        var ifaddr: UnsafeMutablePointer<ifaddrs>?
        guard getifaddrs(&ifaddr) == 0, let first = ifaddr else { return [] }
        defer { freeifaddrs(ifaddr) }
        for ptr in sequence(first: first, next: { $0.pointee.ifa_next }) {
            let flags = Int32(ptr.pointee.ifa_flags)
            guard flags & IFF_UP != 0, let sa = ptr.pointee.ifa_addr,
                sa.pointee.sa_family == UInt8(AF_INET)
            else { continue }
            let name = String(cString: ptr.pointee.ifa_name)
            guard name == "lo0" || name.hasPrefix("en") || name.hasPrefix("bridge") else { continue }
            var host = [CChar](repeating: 0, count: Int(NI_MAXHOST))
            if getnameinfo(
                sa, socklen_t(sa.pointee.sa_len), &host, socklen_t(host.count), nil, 0, NI_NUMERICHOST)
                == 0
            {
                let address = String(cString: host)
                if address.hasPrefix("169.254.") { continue }  // link-local
                result.append(NetworkAddress(interface: name, address: address))
            }
        }
        return result.sorted { a, b in
            func rank(_ x: NetworkAddress) -> Int {
                x.interface == "en0" ? 0 : x.interface == "lo0" ? 9 : 5
            }
            return (rank(a), a.interface) < (rank(b), b.interface)
        }
    }
}
