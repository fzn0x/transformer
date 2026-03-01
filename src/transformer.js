/**
 * Full Transformer Model
 *
 * Combines all components into the complete sequence-to-sequence model
 * from "Attention Is All You Need" (Vaswani et al., 2017).
 *
 * Architecture:
 *   src → TokenEmbedding → Encoder (×N) ─────────────────────────┐
 *   tgt → TokenEmbedding → Decoder (×N, with cross-attn to enc) → Linear → Softmax
 */

'use strict';

const { xavierUniform, matmul, addBias, softmax } = require('./matrix');
const { TokenEmbedding } = require('./embedding');
const { Encoder, Decoder } = require('./encoder_decoder');
const { causalMask } = require('./attention');

class Transformer {
    /**
     * @param {object} config
     * @param {number} config.srcVocabSize  - source vocabulary size
     * @param {number} config.tgtVocabSize  - target vocabulary size
     * @param {number} config.dModel        - model dimension (default: 512)
     * @param {number} config.nHeads        - attention heads (default: 8)
     * @param {number} config.nLayers       - encoder/decoder layers (default: 6)
     * @param {number} config.dFF           - feed-forward inner dim (default: 2048)
     * @param {number} config.maxLen        - max sequence length (default: 5000)
     */
    constructor({
        srcVocabSize,
        tgtVocabSize,
        dModel = 512,
        nHeads = 8,
        nLayers = 6,
        dFF = 2048,
        maxLen = 5000,
    } = {}) {
        this.config = { srcVocabSize, tgtVocabSize, dModel, nHeads, nLayers, dFF, maxLen };

        // ── Embeddings ──────────────────────────────────────────────
        this.srcEmbedding = new TokenEmbedding(srcVocabSize, dModel, maxLen);
        this.tgtEmbedding = new TokenEmbedding(tgtVocabSize, dModel, maxLen);

        // ── Encoder & Decoder ────────────────────────────────────────
        this.encoder = new Encoder(nLayers, dModel, nHeads, dFF);
        this.decoder = new Decoder(nLayers, dModel, nHeads, dFF);

        // ── Output projection: [dModel → tgtVocabSize] ───────────────
        // In the original paper, weights are tied with the target embedding matrix.
        // Here we use a separate linear layer for clarity.
        this.W_out = xavierUniform(dModel, tgtVocabSize);
        this.b_out = new Float32Array(tgtVocabSize);
    }

    /**
     * Encode a source sequence.
     *
     * @param {number[]} srcTokens  - source token IDs
     * @returns {Float32Array[]}    - encoder output [srcLen × dModel]
     */
    encode(srcTokens) {
        const srcEmb = this.srcEmbedding.forward(srcTokens);
        return this.encoder.forward(srcEmb);
    }

    /**
     * Decode a target sequence given encoder output.
     *
     * @param {number[]}     tgtTokens  - target token IDs seen so far
     * @param {Float32Array[]} encOutput  - from encode()
     * @returns {Float32Array[]}          - [tgtLen × tgtVocabSize] log-probabilities
     */
    decode(tgtTokens, encOutput) {
        const tgtLen = tgtTokens.length;
        const tgtEmb = this.tgtEmbedding.forward(tgtTokens);

        // Build causal mask so each target position can only attend to past positions
        const mask = causalMask(tgtLen);

        const decOutput = this.decoder.forward(tgtEmb, encOutput, mask);

        // Project to vocabulary and apply softmax
        const logits = addBias(matmul(decOutput, this.W_out), this.b_out);
        const probs = softmax(logits);
        return probs;
    }

    /**
     * Full forward pass (training mode — teacher forcing).
     *
     * @param {number[]} srcTokens  - source sequence token IDs
     * @param {number[]} tgtTokens  - target sequence token IDs (shifted right: [SOS, t1, t2, ...])
     * @returns {{ probs: Float32Array[], encOutput: Float32Array[] }}
     */
    forward(srcTokens, tgtTokens) {
        const encOutput = this.encode(srcTokens);
        const probs = this.decode(tgtTokens, encOutput);
        return { probs, encOutput };
    }

    /**
     * Greedy autoregressive decoding (inference mode).
     *
     * Generates one token at a time by taking the argmax of the output distribution.
     *
     * @param {number[]} srcTokens   - source sequence
     * @param {number}   sosToken    - start-of-sequence token ID
     * @param {number}   eosToken    - end-of-sequence token ID
     * @param {number}   maxNewTokens
     * @returns {number[]}            - generated token IDs (excluding SOS)
     */
    greedyDecode(srcTokens, sosToken, eosToken, maxNewTokens = 50) {
        const encOutput = this.encode(srcTokens);
        const generated = [sosToken];

        for (let step = 0; step < maxNewTokens; step++) {
            const probs = this.decode(generated, encOutput);
            // Take the last token's probability distribution
            const lastRow = probs[probs.length - 1];
            // Greedy: pick token with highest probability
            const nextToken = argmax(lastRow);
            generated.push(nextToken);

            if (nextToken === eosToken) break;
        }

        // Return generated tokens excluding the initial SOS
        return generated.slice(1);
    }

    /**
     * Count total parameters (approximate)
     */
    countParameters() {
        const c = this.config;
        const { dModel: d, nHeads: h, nLayers: N, dFF, srcVocabSize: srcV, tgtVocabSize: tgtV } = c;

        const embParams = srcV * d + tgtV * d;
        const attnParams = 4 * d * d;           // W_Q, W_K, W_V, W_O
        const ffnParams = 2 * d * dFF;         // W1, W2
        const normParams = 2 * d;               // gamma + beta
        const layerParams = attnParams + ffnParams + 2 * normParams;
        const encParams = N * layerParams;
        const decParams = N * (layerParams + attnParams + normParams); // extra cross-attn
        const outputParams = d * tgtV;

        return embParams + encParams + decParams + outputParams;
    }

    /**
     * Print a summary of the model architecture
     */
    summary() {
        const c = this.config;
        console.log('\n' + '═'.repeat(55));
        console.log('  TRANSFORMER MODEL SUMMARY');
        console.log('═'.repeat(55));
        console.log(`  Source Vocab Size : ${c.srcVocabSize.toLocaleString()}`);
        console.log(`  Target Vocab Size : ${c.tgtVocabSize.toLocaleString()}`);
        console.log(`  d_model           : ${c.dModel}`);
        console.log(`  Attention Heads   : ${c.nHeads}`);
        console.log(`  d_k / d_v         : ${c.dModel / c.nHeads}`);
        console.log(`  Encoder Layers    : ${c.nLayers}`);
        console.log(`  Decoder Layers    : ${c.nLayers}`);
        console.log(`  d_ff              : ${c.dFF}`);
        console.log(`  Max Sequence Len  : ${c.maxLen}`);
        console.log('─'.repeat(55));
        console.log(`  Parameters (est.) : ~${(this.countParameters() / 1e6).toFixed(1)}M`);
        console.log('═'.repeat(55));
    }
}

/**
 * Helper: index of maximum value in a typed array
 */
function argmax(arr) {
    let best = 0;
    let bestVal = arr[0];
    for (let i = 1; i < arr.length; i++) {
        if (arr[i] > bestVal) {
            bestVal = arr[i];
            best = i;
        }
    }
    return best;
}

module.exports = { Transformer, argmax };