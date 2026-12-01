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
    let gib = 1024 * 1024 * 1024
    let cache = 256 * 1024 * 1024

    @Test func tightDeviceGetsSmallButUsableContext() {
        // ~2 GiB of headroom left after loading the 3.9 GiB weights.
        let tokens = ContextBudget.maxTokens(availableBytes: 2 * gib, cacheLimitBytes: cache)
        #expect(tokens >= 4096 && tokens <= 12288)
        #expect(tokens % 1024 == 0)
    }

    @Test func roomyDeviceAllowsFullContext() {
        let tokens = ContextBudget.maxTokens(availableBytes: 5 * gib, cacheLimitBytes: cache)
        #expect(tokens >= 32_768)
    }

    @Test func noHeadroomFallsBackToMinimum() {
        #expect(ContextBudget.maxTokens(availableBytes: 100, cacheLimitBytes: cache) == 1024)
    }
}
