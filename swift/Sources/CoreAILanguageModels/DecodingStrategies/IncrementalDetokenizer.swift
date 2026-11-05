// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import Tokenizers

/// Turns a growing sequence of generated tokens into streamed text deltas.
///
/// Each step decodes only a short trailing window instead of every generated token, so a length-N generation does
/// O(N) decode work rather than O(N²). The window starts at the tokens that produced the previous stable delta: they
/// give the tokenizer the left context it needs (for example a SentencePiece leading space) so that the window text
/// past the context text is the same as the full decode would give.
///
/// Deltas are sliced by Unicode scalars, not `Character`s. A token that extends the previous grapheme cluster (a ZWJ
/// emoji piece, a combining mark, an Indic vowel sign) leaves the `Character` count unchanged, so a `Character`-wise
/// diff either re-emits or drops text; a scalar-wise diff yields exactly the new scalars, and the deltas concatenate
/// to the decoded text.
///
/// Trailing U+FFFD means the window ends in an incomplete UTF-8 sequence (a multi-byte character split across
/// byte-fallback tokens). That part is held back until a later token completes it, and the window does not move past
/// it.
struct IncrementalDetokenizer {
    /// Tokens from the start of the context to the newest token.
    private var window: [Int] = []
    /// Number of leading `window` tokens that are context only: their text was emitted by an earlier delta.
    private var contextCount = 0
    /// Scalars of the current window's new text already emitted ahead of a trailing incomplete sequence.
    private var emittedScalarCount = 0

    /// Number of tokens the next step decodes, not counting the token it appends. Stays small however long the
    /// generation runs.
    var windowTokenCount: Int { window.count }

    /// Appends `token` and returns the text it makes stable.
    ///
    /// - Returns: The new text (possibly empty), and whether it is complete. `isComplete` is false while the window
    ///   ends in an incomplete UTF-8 sequence that is being held back.
    mutating func append(_ token: Int, tokenizer: any Tokenizer) -> (text: String, isComplete: Bool) {
        window.append(token)
        let newText = decodeNewText(tokenizer: tokenizer)
        let isComplete = newText.last != "\u{FFFD}"
        let stable = isComplete ? newText[...] : newText.dropLast(while: { $0 == "\u{FFFD}" })

        let delta = String(String.UnicodeScalarView(stable.dropFirst(emittedScalarCount)))
        if isComplete, !stable.isEmpty {
            // The window text is final: its tokens become the context for the next step.
            window.removeFirst(contextCount)
            contextCount = window.count
            emittedScalarCount = 0
        } else {
            emittedScalarCount = max(emittedScalarCount, stable.count)
        }
        return (delta, isComplete)
    }

    /// Returns the text not yet emitted, including any incomplete trailing sequence, and resets the window.
    mutating func flush(tokenizer: any Tokenizer) -> String {
        let newText = decodeNewText(tokenizer: tokenizer)
        let remaining = String(String.UnicodeScalarView(newText.dropFirst(emittedScalarCount)))
        self = IncrementalDetokenizer()
        return remaining
    }

    /// Scalars of the window text past its context text.
    private func decodeNewText(tokenizer: any Tokenizer) -> Substring.UnicodeScalarView {
        let contextText = contextCount == 0 ? "" : tokenizer.decode(tokens: Array(window[..<contextCount]))
        let windowText = tokenizer.decode(tokens: window)
        let common = zip(contextText.unicodeScalars, windowText.unicodeScalars).prefix(while: { $0 == $1 }).count
        return Substring(windowText).unicodeScalars.dropFirst(common)
    }
}

extension Substring.UnicodeScalarView {
    fileprivate func dropLast(while predicate: (Unicode.Scalar) -> Bool) -> Substring.UnicodeScalarView {
        var end = endIndex
        while end > startIndex, predicate(self[index(before: end)]) {
            end = index(before: end)
        }
        return self[startIndex..<end]
    }
}
