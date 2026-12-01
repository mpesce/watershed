import Foundation
import Testing

@testable import WatershedCore

struct ReasoningSplitterTests {
    func run(_ chunks: [String], thinking: Bool = true) -> (reasoning: String, content: String) {
        var splitter = ReasoningSplitter(startsInReasoning: thinking)
        var reasoning = ""
        var content = ""
        for piece in chunks.flatMap({ splitter.feed($0) }) + splitter.finish() {
            switch piece {
            case .reasoning(let s): reasoning += s
            case .content(let s): content += s
            }
        }
        return (reasoning, content)
    }

    @Test func splitsAtCloseTag() {
        let r = run(["Let me think.\n</think>\n\nThe answer is 4."])
        #expect(r.reasoning == "Let me think.\n")
        #expect(r.content == "The answer is 4.")
    }

    @Test func closeTagSplitAcrossChunks() {
        let r = run(["Hmm", " ok\n</th", "ink>", "\n", "\nHi", " there"])
        #expect(r.reasoning == "Hmm ok\n")
        #expect(r.content == "Hi there")
    }

    @Test func toleratesRepeatedOpenTag() {
        let r = run(["<thi", "nk>\nreason</think>answer"])
        #expect(r.reasoning == "reason")
        #expect(r.content == "answer")
    }

    @Test func nonThinkingIsAllContent() {
        let r = run(["Hello ", "world"], thinking: false)
        #expect(r.reasoning == "")
        #expect(r.content == "Hello world")
    }

    @Test func unterminatedReasoningStaysReasoning() {
        let r = run(["still thinking </th"])
        #expect(r.reasoning == "still thinking </th")
        #expect(r.content == "")
    }

    @Test func lessThanInReasoningIsNotLost() {
        let r = run(["a < b and x <", "y"])
        #expect(r.reasoning == "a < b and x <y")
    }
}

struct StopSequenceTests {
    @Test func stopsWithinChunk() {
        var m = StopSequenceMatcher(["END"])
        let (text, stopped) = m.feed("hello END world")
        #expect(text == "hello ")
        #expect(stopped)
    }

    @Test func stopSplitAcrossChunks() {
        var m = StopSequenceMatcher(["</answer>"])
        let a = m.feed("42</ans")
        #expect(a.text == "42")
        #expect(!a.stopped)
        let b = m.feed("wer> trailing")
        #expect(b.text == "")
        #expect(b.stopped)
    }

    @Test func partialThatDoesNotMatchIsReleased() {
        var m = StopSequenceMatcher(["STOP"])
        let a = m.feed("ST")
        #expect(a.text == "")
        let b = m.feed("AY")
        #expect(b.text == "STAY")
        #expect(m.finish() == "")
    }
}

struct RequestDecodingTests {
    @Test func decodesTypicalRequest() throws {
        let json = """
            {"model":"x","stream":true,"stream_options":{"include_usage":true},
             "max_tokens":100,"stop":"###",
             "messages":[
               {"role":"system","content":"be brief"},
               {"role":"user","content":[{"type":"text","text":"hi"}]},
               {"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function",
                 "function":{"name":"get_weather","arguments":"{\\"city\\":\\"Sydney\\"}"}}]},
               {"role":"tool","tool_call_id":"c1","content":"sunny"}],
             "tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object"}}}],
             "chat_template_kwargs":{"enable_thinking":false}}
            """
        let request = try JSONDecoder().decode(ChatCompletionRequest.self, from: Data(json.utf8))
        #expect(request.stream == true)
        #expect(request.streamOptions?.includeUsage == true)
        #expect(request.stop?.values == ["###"])

        let prepared = try PreparedChat(request)
        #expect(prepared.thinkingEnabled == false)
        #expect(prepared.messages.count == 4)
        #expect(prepared.messages[1]["content"] as? String == "hi")
        let calls = prepared.messages[2]["tool_calls"] as? [[String: any Sendable]]
        let function = calls?.first?["function"] as? [String: any Sendable]
        let args = function?["arguments"] as? [String: any Sendable]
        #expect(args?["city"] as? String == "Sydney")
        #expect(prepared.tools?.count == 1)
    }

    @Test func rejectsImages() throws {
        let json = """
            {"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"x"}}]}]}
            """
        let request = try JSONDecoder().decode(ChatCompletionRequest.self, from: Data(json.utf8))
        #expect(throws: EngineError.self) { try PreparedChat(request) }
    }
}

struct ContextBudgetTests {
    let gib = 1 << 30
    let weights = 4_208_442_376  // MLX memory after loading Bonsai-27B 1-bit

    @Test func iPhone18ProFitsAboutTwentySixThousandTokens() {
        // Measured: 6 GiB limit; peak ≈ weights + 760 MiB + 41.2 KiB/token (64 MiB cache).
        let tokens = ContextBudget.maxTokens(
            limitBytes: 6 * gib, modelBytes: weights, cacheLimitBytes: 64 << 20, kvBits: 8)
        #expect(tokens >= 25_600 && tokens <= 27_648)
        #expect(tokens % 1024 == 0)
        // and the predicted peak at that size stays under the limit
        let peak = weights + (760 << 20) + tokens * 42_189
        #expect(peak < 6 * gib - (256 << 20))
    }

    @Test func fourBitKVFitsAboutFortyThreeThousandTokensOnIPhone() {
        let tokens = ContextBudget.maxTokens(
            limitBytes: 6 * gib, modelBytes: weights, cacheLimitBytes: 64 << 20, kvBits: 4)
        #expect(tokens >= 41_984 && tokens <= 44_032)
        // Measured: 41,909 tokens peaked at 5.75 GiB; extrapolate at 4-bit's per-token cost.
        let peak = Int(5.75 * Double(gib)) + (tokens - 41_909) * (18_432 + 8192)
        #expect(peak < 6 * gib - (128 << 20))
    }

    @Test func defaultCeilingDoesNotHideTheMemoryBudget() {
        // The configured ceiling must sit above what the iPhone fits at 4-bit,
        // so memory, not the ceiling, sets the limit there.
        let config = EngineConfig(modelDirectory: URL(fileURLWithPath: "/"))
        let fourBit = ContextBudget.maxTokens(
            limitBytes: 6 * gib, modelBytes: weights, cacheLimitBytes: 64 << 20, kvBits: 4)
        #expect(config.contextLength > fourBit)
    }

    @Test func kvBytesPerToken() {
        #expect(ContextBudget.bytesPerToken(kvBits: 8) == 34_816 + 8192)
        #expect(ContextBudget.bytesPerToken(kvBits: 4) == 18_432 + 8192)
        #expect(ContextBudget.bytesPerToken(kvBits: nil) == 65_536 + 8192)
    }

    @Test func noHeadroomFallsBackToMinimum() {
        #expect(
            ContextBudget.maxTokens(
                limitBytes: 4 * gib, modelBytes: weights, cacheLimitBytes: 64 << 20, kvBits: 8)
                == 1024)
    }
}
