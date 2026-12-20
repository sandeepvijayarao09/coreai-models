// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import TestUtilities
import Testing
import Tokenizers

@testable import CoreAILanguageModels

/// The deltas `StreamingTextDecoder` returns must concatenate to the decoded text. MockTokenizer
/// emits one token per UTF-8 byte, so every multi-byte character spans several tokens.
@Suite("Streaming text decoder")
struct StreamingTextDecoderTests {
    private let tokenizer = MockTokenizer()

    /// Feeds `text` one byte-token at a time and joins the deltas.
    private func streamed(_ text: String) -> String {
        var decoder = StreamingTextDecoder(tokenizer: tokenizer)
        return tokenizer.encode(text: text).compactMap { decoder.append(Int32($0)) }.joined() + decoder.flush()
    }

    @Test(
        "Deltas concatenate to the decoded text",
        arguments: [
            "plain ascii",
            "a \u{1F600} b",
            "\u{1F600}\u{1F600} twice",
            "caf\u{00E9} au lait",
            "cafe\u{0301} au lait",
            "family \u{1F468}\u{200D}\u{1F469}\u{200D}\u{1F467} ok",
            "\u{0B95}\u{0BB3}\u{0BBF}\u{0BB2}\u{0BCD} tamil",
            "line one\r\nline two\r\n",
        ])
    func concatenates(text: String) {
        #expect(streamed(text) == text)
    }

    @Test("Text after a multi-token character keeps streaming")
    func continuesAfterMultiTokenCharacter() {
        #expect(streamed("ok \u{1F44D} and the rest") == "ok \u{1F44D} and the rest")
    }

    @Test("A partial UTF-8 sequence yields nil until the character completes")
    func holdsPartialSequence() {
        var decoder = StreamingTextDecoder(tokenizer: tokenizer)
        let bytes = Array("\u{1F600}".utf8)
        for byte in bytes.dropLast() {
            #expect(decoder.append(Int32(byte)) == nil)
        }
        #expect(decoder.append(Int32(bytes.last!)) == "\u{1F600}")
    }

    @Test("A generated U+FFFD does not stop the stream")
    func generatedReplacementCharacter() {
        #expect(streamed("a \u{FFFD} b \u{1F600} c") == "a \u{FFFD} b \u{1F600} c")
    }

    @Test("A reply that ends in U+FFFD is streamed by flush")
    func flushesTrailingReplacementCharacter() {
        var decoder = StreamingTextDecoder(tokenizer: tokenizer)
        let deltas = tokenizer.encode(text: "end \u{FFFD}").compactMap { decoder.append(Int32($0)) }
        #expect(deltas.joined() == "end ")
        #expect(decoder.flush() == "\u{FFFD}")
    }

    @Test("Flush returns nothing when no text is held back")
    func flushAfterCompleteText() {
        var decoder = StreamingTextDecoder(tokenizer: tokenizer)
        _ = tokenizer.encode(text: "a \u{1F600}").compactMap { decoder.append(Int32($0)) }
        #expect(decoder.flush() == "")
    }

    @Test("A sequence cut off at the token limit is flushed as the full decode renders it")
    func flushesCutOffSequence() {
        var decoder = StreamingTextDecoder(tokenizer: tokenizer)
        let tokens = Array("hi ".utf8) + Array("\u{1F600}".utf8).prefix(2)
        let deltas = tokens.compactMap { decoder.append(Int32($0)) }
        #expect(deltas.joined() + decoder.flush() == tokenizer.decode(tokens: tokens.map(Int.init)))
    }

    @Test("Text after a stray continuation byte keeps streaming")
    func strayContinuationByte() {
        var decoder = StreamingTextDecoder(tokenizer: tokenizer)
        let tokens = Array("a".utf8) + [0x80] + Array(" b \u{1F600} c".utf8)
        let deltas = tokens.compactMap { decoder.append(Int32($0)) }
        #expect(deltas.joined() == tokenizer.decode(tokens: tokens.map(Int.init)))
        #expect(deltas.last == "c")
    }

    @Test("A run of generated U+FFFD streams before the reply ends")
    func streamsRunOfReplacementCharacters() {
        var decoder = StreamingTextDecoder(tokenizer: tokenizer)
        let text = "a" + String(repeating: "\u{FFFD}", count: 6)
        let deltas = tokenizer.encode(text: text).compactMap { decoder.append(Int32($0)) }
        // Only the last character's bytes may still be part of an incomplete sequence.
        #expect(deltas.joined() == "a" + String(repeating: "\u{FFFD}", count: 5))
        #expect(deltas.joined() + decoder.flush() == text)
    }

    @Test("A run of invalid bytes streams before the reply ends")
    func streamsRunOfInvalidBytes() {
        var decoder = StreamingTextDecoder(tokenizer: tokenizer)
        let tokens = Array("a".utf8) + [UInt8](repeating: 0x80, count: 8)
        let deltas = tokens.compactMap { decoder.append(Int32($0)) }
        let full = tokenizer.decode(tokens: tokens.map(Int.init))
        #expect(deltas.joined() == tokenizer.decode(tokens: tokens.dropLast(3).map(Int.init)))
        #expect(deltas.joined() + decoder.flush() == full)
    }

    @Test("Text after a run of invalid bytes keeps streaming", arguments: [4, 5, 9])
    func streamsAfterRunOfInvalidBytes(count: Int) {
        var decoder = StreamingTextDecoder(tokenizer: tokenizer)
        let tokens = Array("a ".utf8) + [UInt8](repeating: 0xFF, count: count) + Array(" b \u{1F600} c".utf8)
        let deltas = tokens.compactMap { decoder.append(Int32($0)) }
        #expect(deltas.joined() == tokenizer.decode(tokens: tokens.map(Int.init)))
        #expect(decoder.flush() == "")
    }

    @Test("Deltas concatenate to the decoded text for mixed valid, U+FFFD and invalid bytes")
    func mixedBytes() {
        let pieces: [[UInt8]] = [
            Array("a".utf8), Array(" ".utf8), Array("\u{00E9}".utf8), Array("\u{1F600}".utf8),
            Array("\u{FFFD}".utf8), [0x80], [0xFF], [0xF0, 0x9F], [0xE2],
        ]
        var state: UInt64 = 0x9E37_79B9_7F4A_7C15
        for _ in 0..<300 {
            var tokens: [UInt8] = []
            for _ in 0..<24 {
                state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
                tokens += pieces[Int(state >> 33) % pieces.count]
            }
            var decoder = StreamingTextDecoder(tokenizer: tokenizer)
            let streamed = tokens.compactMap { decoder.append(Int32($0)) }.joined() + decoder.flush()
            let expected = tokenizer.decode(tokens: tokens.map(Int.init))
            #expect(streamed.unicodeScalars.elementsEqual(expected.unicodeScalars), "\(tokens)")
        }
    }

    @Test("The \\n of a \\r\\n split across two tokens is streamed")
    func keepsNewlineAfterCarriageReturn() {
        var decoder = StreamingTextDecoder(tokenizer: tokenizer)
        #expect(decoder.append(Int32(UInt8(ascii: "x"))) == "x")
        #expect(decoder.append(Int32(UInt8(ascii: "\r"))) == "\r")
        #expect(decoder.append(Int32(UInt8(ascii: "\n"))) == "\n")
    }

    @Test("A reply after reasoning that contains an emoji is not lost")
    func reasoningWithEmoji() {
        var parser = ThinkTagParser(open: "<think>", close: "</think>")
        let events = parser.consume(streamed("<think>\u{1F914} hmm</think>The answer is 4.")) + parser.flush()
        var reasoning = ""
        var reply = ""
        for event in events {
            switch event {
            case .reasoning(let text): reasoning += text
            case .text(let text): reply += text
            }
        }
        #expect(reasoning == "\u{1F914} hmm")
        #expect(reply == "The answer is 4.")
    }

    /// `QwenSplitTokenizer` has Qwen3's 256 byte-level tokens, so each emoji spans several tokens.
    @Test("A byte-level BPE tokenizer streams the text after an emoji")
    func qwenByteLevel() async throws {
        let tokenizer = try await AutoTokenizer.from(
            modelFolder: try #require(TestResources.url(for: "QwenSplitTokenizer")))
        let text = "ok \u{1F44D} and \u{1F914}\r\nnext line"
        let ids = tokenizer.encode(text: text, addSpecialTokens: false)
        #expect(ids.count > text.unicodeScalars.count)

        var decoder = StreamingTextDecoder(tokenizer: tokenizer)
        #expect(ids.compactMap { decoder.append(Int32($0)) }.joined() == text)
    }
}
