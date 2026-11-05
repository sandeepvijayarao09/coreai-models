// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import TestUtilities
import Testing
import Tokenizers

@testable import CoreAILanguageModels

/// Tokenizer whose token `i` decodes to the bytes `pieces[i]`, so tests can split text at any byte. Counts the tokens
/// passed to `decode` so tests can bound the decode work.
final class PieceTokenizer: Tokenizer, @unchecked Sendable {
    let pieces: [[UInt8]]
    /// Drops one leading space from every decode, like a SentencePiece `Metaspace` decoder.
    let stripsLeadingSpace: Bool
    private(set) var decodedTokenCount = 0

    init(pieces: [[UInt8]], stripsLeadingSpace: Bool = false) {
        self.pieces = pieces
        self.stripsLeadingSpace = stripsLeadingSpace
    }

    convenience init(pieces: [String], stripsLeadingSpace: Bool = false) {
        self.init(pieces: pieces.map { Array($0.utf8) }, stripsLeadingSpace: stripsLeadingSpace)
    }

    /// Tokens `0..<pieces.count`, in order.
    var tokens: [Int] { Array(pieces.indices) }

    var bosToken: String? { nil }
    var bosTokenId: Int? { nil }
    var eosToken: String? { nil }
    var eosTokenId: Int? { nil }
    var unknownToken: String? { nil }
    var unknownTokenId: Int? { nil }

    func decode(tokens: [Int]) -> String {
        decodedTokenCount += tokens.count
        let text = String(decoding: tokens.flatMap { pieces[$0] }, as: UTF8.self)
        return stripsLeadingSpace && text.hasPrefix(" ") ? String(text.dropFirst()) : text
    }

    func decode(tokens: [Int], skipSpecialTokens: Bool) -> String { decode(tokens: tokens) }
    func encode(text: String) -> [Int] { [] }
    func encode(text: String, addSpecialTokens: Bool) -> [Int] { [] }
    func callAsFunction(_ text: String, addSpecialTokens: Bool) -> [Int] { [] }
    func tokenize(text: String) -> [String] { [] }
    func convertTokenToId(_ token: String) -> Int? { nil }
    func convertIdToToken(_ id: Int) -> String? { nil }
    func convertTokensToIds(_ tokens: [String]) -> [Int?] { tokens.map { convertTokenToId($0) } }
    func convertIdsToTokens(_ ids: [Int]) -> [String?] { ids.map { convertIdToToken($0) } }
    func applyChatTemplate(messages: [Message]) throws -> [Int] { [] }
    func applyChatTemplate(messages: [Message], tools: [ToolSpec]?) throws -> [Int] { [] }
    func applyChatTemplate(messages: [Message], tools: [ToolSpec]?, additionalContext: [String: any Sendable]?) throws
        -> [Int]
    { [] }
    func applyChatTemplate(messages: [Message], chatTemplate: ChatTemplateArgument) throws -> [Int] { [] }
    func applyChatTemplate(messages: [Message], chatTemplate: String) throws -> [Int] { [] }
    func applyChatTemplate(
        messages: [Message], chatTemplate: ChatTemplateArgument?, addGenerationPrompt: Bool, truncation: Bool,
        maxLength: Int?, tools: [ToolSpec]?
    ) throws -> [Int] { [] }
    func applyChatTemplate(
        messages: [Message], chatTemplate: ChatTemplateArgument?, addGenerationPrompt: Bool, truncation: Bool,
        maxLength: Int?, tools: [ToolSpec]?, additionalContext: [String: any Sendable]?
    ) throws -> [Int] { [] }
    func applyChatTemplate(messages: [[String: String]]) throws -> [Int] { [] }
}

@Suite("Incremental detokenizer")
struct IncrementalDetokenizerTests {
    /// Streams every token of `tokenizer` and returns each step's delta, then the flushed remainder.
    private func stream(_ tokenizer: PieceTokenizer) -> (deltas: [String], flushed: String) {
        var detokenizer = IncrementalDetokenizer()
        let deltas = tokenizer.tokens.map { detokenizer.append($0, tokenizer: tokenizer).text }
        return (deltas, detokenizer.flush(tokenizer: tokenizer))
    }

    @Test("A ZWJ emoji built across tokens streams each piece once")
    func zwjEmoji() {
        let pieces = ["family ", "\u{1F468}", "\u{200D}", "\u{1F469}", "\u{200D}\u{1F467}", " ok"]
        let (deltas, flushed) = stream(PieceTokenizer(pieces: pieces))
        #expect(deltas == pieces)
        #expect(flushed.isEmpty)
    }

    @Test("Combining marks and Indic signs stream as their own scalars")
    func combiningMarks() {
        let pieces = ["cafe", "\u{0301}", " au lait ", "\u{0B95}\u{0BB3}", "\u{0BBF}", "\u{0BB2}", "\u{0BCD}"]
        let (deltas, _) = stream(PieceTokenizer(pieces: pieces))
        #expect(deltas == pieces)
        // `Character` count does not grow for the extending tokens; scalar slicing still yields them.
        #expect(deltas.joined().unicodeScalars.elementsEqual(pieces.joined().unicodeScalars))
    }

    @Test("A multi-byte character split across tokens is held until complete")
    func splitUTF8() {
        let smile = Array("\u{1F600}".utf8)
        let tokenizer = PieceTokenizer(pieces: [[0x61], [smile[0]], [smile[1]], [smile[2]], [smile[3]], [0x62]])
        var detokenizer = IncrementalDetokenizer()
        let steps = tokenizer.tokens.map { detokenizer.append($0, tokenizer: tokenizer) }
        #expect(steps.map(\.text) == ["a", "", "", "", "\u{1F600}", "b"])
        #expect(steps.map(\.isComplete) == [true, false, false, false, true, true])
    }

    @Test("Text ahead of an incomplete character is emitted without waiting")
    func textBeforeSplitUTF8() {
        let euro = Array("\u{20AC}".utf8)
        let tokenizer = PieceTokenizer(pieces: [Array("ab".utf8) + [euro[0]], [euro[1], euro[2]] + Array("c".utf8)])
        let (deltas, _) = stream(tokenizer)
        #expect(deltas == ["ab", "\u{20AC}c"])
    }

    @Test("Flush emits a trailing incomplete sequence the way a full decode would")
    func flushIncomplete() {
        let tokenizer = PieceTokenizer(pieces: [[0x61], [0xF0, 0x9F]])
        let (deltas, flushed) = stream(tokenizer)
        #expect(deltas == ["a", ""])
        #expect(deltas.joined() + flushed == tokenizer.decode(tokens: tokenizer.tokens))
    }

    @Test("Context tokens keep a stripped leading space out of later deltas")
    func leadingSpaceContext() {
        let tokenizer = PieceTokenizer(pieces: [" Hello", " world", "!", " Bye"], stripsLeadingSpace: true)
        let (deltas, _) = stream(tokenizer)
        #expect(deltas == ["Hello", " world", "!", " Bye"])
        #expect(deltas.joined() == tokenizer.decode(tokens: tokenizer.tokens))
    }

    @Test("Decode work per token does not grow with sequence length")
    func linearDecodeWork() {
        let count = 4_000
        // Mix ASCII, grapheme-extending scalars and byte-split characters.
        let unit: [[UInt8]] = [
            Array("ab ".utf8), Array("e\u{0301}".utf8), [0xE2], [0x82, 0xAC], Array("\u{200D}".utf8),
        ]
        let pieces = (0..<count).map { unit[$0 % unit.count] }
        let tokenizer = PieceTokenizer(pieces: pieces)

        var detokenizer = IncrementalDetokenizer()
        var text = ""
        var largestWindow = 0
        for token in tokenizer.tokens {
            text += detokenizer.append(token, tokenizer: tokenizer).text
            largestWindow = max(largestWindow, detokenizer.windowTokenCount)
        }
        text += detokenizer.flush(tokenizer: tokenizer)
        let decodedByStream = tokenizer.decodedTokenCount

        #expect(text == tokenizer.decode(tokens: tokenizer.tokens))
        #expect(largestWindow <= 3)
        // Re-decoding the whole sequence each step would submit count * (count + 1) / 2 (about 8M) tokens.
        #expect(decodedByStream <= 6 * count)
    }
}
