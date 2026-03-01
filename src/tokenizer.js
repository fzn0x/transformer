/**
 * Simple word-level tokenizer for demonstration purposes.
 *
 * Builds a vocabulary from training sentences and handles:
 * - Special tokens: [PAD], [UNK], [SOS], [EOS]
 * - Encoding: text → token IDs
 * - Decoding: token IDs → text
 */

'use strict';

const PAD_TOKEN = '[PAD]';
const UNK_TOKEN = '[UNK]';
const SOS_TOKEN = '[SOS]';
const EOS_TOKEN = '[EOS]';

const SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN, SOS_TOKEN, EOS_TOKEN];

class Tokenizer {
    constructor() {
        this.wordToId = new Map();
        this.idToWord = new Map();

        // Add special tokens first
        for (const tok of SPECIAL_TOKENS) {
            this._addToken(tok);
        }
    }

    _addToken(token) {
        if (!this.wordToId.has(token)) {
            const id = this.wordToId.size;
            this.wordToId.set(token, id);
            this.idToWord.set(id, token);
        }
    }

    /**
     * Build vocabulary from a list of sentences
     * @param {string[]} sentences
     */
    fit(sentences) {
        for (const sentence of sentences) {
            for (const word of tokenize(sentence)) {
                this._addToken(word.toLowerCase());
            }
        }
        return this;
    }

    get vocabSize() {
        return this.wordToId.size;
    }

    get padId() { return this.wordToId.get(PAD_TOKEN); }
    get unkId() { return this.wordToId.get(UNK_TOKEN); }
    get sosId() { return this.wordToId.get(SOS_TOKEN); }
    get eosId() { return this.wordToId.get(EOS_TOKEN); }

    /**
     * Encode a sentence to token IDs (with SOS/EOS)
     * @param {string} sentence
     * @param {boolean} addSpecial  - wrap with [SOS] and [EOS]
     * @returns {number[]}
     */
    encode(sentence, addSpecial = true) {
        const words = tokenize(sentence).map(w => w.toLowerCase());
        const ids = words.map(w => this.wordToId.get(w) ?? this.unkId);
        if (addSpecial) {
            return [this.sosId, ...ids, this.eosId];
        }
        return ids;
    }

    /**
     * Decode token IDs back to a string
     * @param {number[]} ids
     * @param {boolean} skipSpecial  - remove special tokens from output
     * @returns {string}
     */
    decode(ids, skipSpecial = true) {
        const specialSet = new Set(SPECIAL_TOKENS);
        return ids
            .map(id => this.idToWord.get(id) ?? UNK_TOKEN)
            .filter(w => !skipSpecial || !specialSet.has(w))
            .join(' ');
    }
}

/**
 * Simple whitespace + punctuation tokenizer
 */
function tokenize(text) {
    return text
        .replace(/([.,!?;:"])/g, ' $1 ')
        .trim()
        .split(/\s+/)
        .filter(Boolean);
}

module.exports = { Tokenizer, tokenize, PAD_TOKEN, UNK_TOKEN, SOS_TOKEN, EOS_TOKEN };