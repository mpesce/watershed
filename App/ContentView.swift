import SwiftUI
import WatershedCore

struct ContentView: View {
    @Environment(AppModel.self) private var model

    private var contextDescription: String {
        let configured = model.engineConfig.contextLength
        guard let effective = model.effectiveContext, effective < configured else {
            return "\(configured) tokens"
        }
        return "\(effective) tokens (memory-limited)"
    }

    var body: some View {
        @Bindable var model = model
        NavigationStack {
            List {
                Section {
                    StatusRow(model: model)
                }

                Section {
                    ForEach(model.addresses) { address in
                        EndpointRow(
                            label: address.label,
                            url: "http://\(address.address):\(model.port)/v1")
                    }
                    if model.addresses.isEmpty {
                        Text("No network interfaces found").foregroundStyle(.secondary)
                    }
                } header: {
                    Text("OpenAI-compatible endpoint")
                } footer: {
                    Text(
                        "Use any of these as the base URL. Other apps on this iPhone can use 127.0.0.1, but only while Watershed stays in the foreground: iOS doesn't let background apps use the GPU."
                    )
                }

                Section("Model") {
                    LabeledContent("Model", value: model.engineConfig.modelID)
                    LabeledContent("Context", value: contextDescription)
                    LabeledContent(
                        "KV cache",
                        value: model.kvBits.map { "\($0)-bit" } ?? "16-bit")
                    LabeledContent("MLX memory", value: AppModel.format(bytes: model.mlxActiveMemory))
                    LabeledContent("MLX peak", value: AppModel.format(bytes: model.mlxPeakMemory))
                    if let gpu = DeviceCapabilities.backgroundGPU {
                        LabeledContent("Background GPU", value: gpu ? "supported" : "not supported")
                    }
                    LabeledContent("Thermal state", value: DeviceCapabilities.thermalState)
                    LabeledContent(
                        "App headroom",
                        value: model.availableMemory > 0
                            ? AppModel.format(bytes: model.availableMemory) : "n/a")
                }

                Section("Activity") {
                    LabeledContent("Requests", value: "\(model.requestsServed)")
                    if let prompt = model.generating {
                        LabeledContent("Now", value: "generating (\(prompt) prompt tokens)")
                    }
                    if let s = model.lastSummary {
                        LabeledContent(
                            "Last prompt",
                            value: String(
                                format: "%d tok @ %.0f tok/s", s.usage.promptTokens,
                                s.promptTokensPerSecond))
                        LabeledContent(
                            "Last output",
                            value: String(
                                format: "%d tok @ %.1f tok/s", s.usage.completionTokens,
                                s.tokensPerSecond))
                    }
                }

                Section {
                    Toggle("Keep screen awake", isOn: $model.keepScreenAwake)
                    Toggle("Longer context (4-bit KV cache)", isOn: $model.fourBitKV)
                    TextField("API key (optional)", text: $model.apiKey)
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                        .font(.body.monospaced())
                        .onSubmit { model.persistAPIKey() }
                } header: {
                    Text("Settings")
                } footer: {
                    Text(
                        "4-bit KV fits about 43K tokens of context on iPhone 18 Pro (8-bit about 26K), slightly less precise. If an API key is set, clients must send \"Authorization: Bearer <key>\"."
                    )
                }

                Section("Log") {
                    ForEach(model.log.reversed()) { line in
                        VStack(alignment: .leading, spacing: 2) {
                            Text(line.time, style: .time)
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                            Text(line.text)
                                .font(.caption.monospaced())
                                .textSelection(.enabled)
                        }
                    }
                }
            }
            .navigationTitle("Watershed")
            .refreshable { model.refreshAddresses() }
        }
    }
}

private struct StatusRow: View {
    let model: AppModel

    var body: some View {
        HStack(spacing: 12) {
            switch model.modelStatus {
            case .loading:
                ProgressView()
                Text("Loading Bonsai 27B…")
            case .ready where model.paused:
                Image(systemName: "pause.circle.fill").foregroundStyle(.orange)
                Text("Paused (not in foreground)")
            case .ready:
                Image(systemName: "checkmark.circle.fill").foregroundStyle(.green)
                VStack(alignment: .leading) {
                    Text("Serving on port \(String(model.port))")
                    Text("listener \(model.listenerStatus)")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            case .failed(let message):
                Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.red)
                Text(message).font(.caption)
            }
        }
    }
}

private struct EndpointRow: View {
    let label: String
    let url: String

    var body: some View {
        Button {
            UIPasteboard.general.string = url
        } label: {
            VStack(alignment: .leading, spacing: 2) {
                Text(label).font(.caption).foregroundStyle(.secondary)
                HStack {
                    Text(url).font(.body.monospaced()).foregroundStyle(.primary)
                    Spacer()
                    Image(systemName: "doc.on.doc").foregroundStyle(.tint)
                }
            }
        }
    }
}
