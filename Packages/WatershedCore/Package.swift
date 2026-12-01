// swift-tools-version: 6.2

import PackageDescription

let package = Package(
    name: "WatershedCore",
    platforms: [
        .iOS(.v18),
        .macOS(.v15),
    ],
    products: [
        .library(name: "WatershedCore", targets: ["WatershedCore"]),
        .executable(name: "watershed-cli", targets: ["watershed-cli"]),
    ],
    dependencies: [
        // PrismML's fork of mlx-swift (upstream 0.32.3 + 1-bit Metal/CPU kernels),
        // vendored by scripts/fetch_deps.sh because the fork's mlx-c submodule
        // points at a private repo. As a root-level local package with the same
        // identity ("mlx-swift") it overrides the upstream mlx-swift that
        // mlx-swift-lm asks for; SwiftPM prints a "conflicting identity"
        // warning, which is the override working.
        .package(path: "../../Vendor/mlx-swift"),
        // 3.32.3 is the release built against mlx-swift 0.32.3 and includes the
        // Qwen3.5 / 3.6 hybrid-attention architecture (model_type "qwen3_5").
        .package(url: "https://github.com/ml-explore/mlx-swift-lm", exact: "3.32.3"),
        .package(url: "https://github.com/huggingface/swift-transformers", exact: "1.4.0"),
    ],
    targets: [
        .target(
            name: "WatershedCore",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXLLM", package: "mlx-swift-lm"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "Tokenizers", package: "swift-transformers"),
            ]
        ),
        .executableTarget(
            name: "watershed-cli",
            dependencies: ["WatershedCore"]
        ),
        .testTarget(
            name: "WatershedCoreTests",
            dependencies: ["WatershedCore"]
        ),
    ]
)
