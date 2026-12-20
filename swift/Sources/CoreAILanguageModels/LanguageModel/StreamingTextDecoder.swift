// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Tokenizers

/// Turns generated token IDs into text deltas for a FoundationModels channel.
///
/// Decoding the whole reply at every step costs O(N²), so each step decodes only a short window:
/// the newest tokens that decode on their own to complete text, plus the new token. In the steady
/// state that is the previous token, which SentencePiece needs to restore the next token's leading
/// space. When the previous token ends a character that byte-level BPE split across several
/// tokens, it does not decode on its own, so the window reaches back to where the character starts.
/// A one-token window there would start every later decode with U+FFFD, and the stream would
/// never emit again.
struct StreamingTextDecoder {
    private let tokenizer: any Tokenizer
    private var window: [Int] = []
    private var windowText = ""
    /// The tokens at the end of `window` appended since `windowText` was last brought up to date.
    private var held = 0

    /// An incomplete UTF-8 sequence is at most 3 bytes and every token adds at least one byte, so
    /// it starts in one of the last 3 tokens: anything held back longer than that is final.
    private static let maxIncompleteTokens = 3

    init(tokenizer: any Tokenizer) {
        self.tokenizer = tokenizer
    }

    /// The text that `token` adds, or `nil` while the decode ends in U+FFFD, which an incomplete
    /// UTF-8 sequence that a later token completes decodes to.
    mutating func append(_ token: Int32) -> String? {
        window.append(Int(token))
        held += 1
        let text = tokenizer.decode(tokens: window)
        // Check the end of the whole decode, not only the new text: some tokenizers emit one U+FFFD
        // per decode of an incomplete sequence rather than one per byte, so two partial tokens in a
        // row can decode to the same text and leave no new text to check. A U+FFFD before the end
        // is final (a generated U+FFFD, a stray continuation byte), and the next token streams it.
        guard !Self.isIncomplete(text) else { return releaseFinalText(text) }

        let delta = Self.delta(from: windowText, to: text)

        // Keep the shortest suffix of the window that decodes to complete text. The whole window
        // just did, so the search always ends.
        for start in window.indices.reversed() {
            let suffix = Array(window[start...])
            let suffixText = start == window.startIndex ? text : tokenizer.decode(tokens: suffix)
            if !Self.isIncomplete(suffixText) {
                window = suffix
                windowText = suffixText
                break
            }
        }
        held = 0
        return delta
    }

    /// While the decode ends in U+FFFD, streams the text before the last `maxIncompleteTokens`
    /// tokens, which no later token can change (a run of generated U+FFFD, or invalid bytes), and
    /// keeps the window from growing. Returns `nil` while every held token may still be part of an
    /// incomplete sequence.
    private mutating func releaseFinalText(_ text: String) -> String? {
        guard held > Self.maxIncompleteTokens else { return nil }
        let firstHeld = window.count - held
        // Release up to the latest split that leaves the last `maxIncompleteTokens` tokens held and
        // falls between characters: a split inside a character decodes each side to U+FFFD.
        for end in stride(from: window.count - Self.maxIncompleteTokens, to: firstHeld, by: -1) {
            let finalText = tokenizer.decode(tokens: Array(window[..<end]))
            let heldText = tokenizer.decode(tokens: Array(window[end...]))
            guard Self.sameScalars(finalText + heldText, text) else { continue }

            // Keep the shortest run before the split that decodes on its own as it does in place,
            // as context for the held tokens, as the steady state does. Starting at the window's
            // first token always does.
            for start in stride(from: end - 1, through: 0, by: -1) {
                let anchorText = tokenizer.decode(tokens: Array(window[start..<end]))
                let before = tokenizer.decode(tokens: Array(window[..<start]))
                guard Self.sameScalars(before + anchorText, finalText) else { continue }
                let delta = Self.delta(from: windowText, to: finalText)
                window = Array(window[start...])
                windowText = anchorText
                held = window.count - (end - start)
                return delta.isEmpty ? nil : delta
            }
        }
        return nil
    }

    /// The text held back since the last delta, as the full decode renders it. Call once after the
    /// last token: a reply that ends in U+FFFD (generated, or a sequence cut off by the token limit)
    /// is otherwise never streamed.
    mutating func flush() -> String {
        let delta = Self.delta(from: windowText, to: tokenizer.decode(tokens: window))
        window = []
        windowText = ""
        held = 0
        return delta
    }

    /// Compares Unicode scalars, not Characters: a token can join the previous Character (the \n of
    /// a \r\n, a combining mark, a ZWJ sequence), and a Character diff then drops it.
    private static func delta(from old: String, to new: String) -> String {
        let common = zip(new.unicodeScalars, old.unicodeScalars).prefix(while: { $0 == $1 }).count
        return String(String.UnicodeScalarView(new.unicodeScalars.dropFirst(common)))
    }

    private static func sameScalars(_ lhs: String, _ rhs: String) -> Bool {
        lhs.unicodeScalars.elementsEqual(rhs.unicodeScalars)
    }

    private static func isIncomplete(_ text: String) -> Bool {
        text.unicodeScalars.last == "\u{FFFD}"
    }
}
