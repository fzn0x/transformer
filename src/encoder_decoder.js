/**
 * Encoder and Decoder Layers
 *
 * EncoderLayer:
 *   1. Multi-Head Self-Attention
 *   2. Add & LayerNorm (residual connection)
 *   3. Feed-Forward Network
 *   4. Add & LayerNorm (residual connection)
 *
 * DecoderLayer:
 *   1. Masked Multi-Head Self-Attention (causal)
 *   2. Add & LayerNorm
 *   3. Cross-Attention (Q from decoder, K/V from encoder)
 *   4. Add & LayerNorm
 *   5. Feed-Forward Network
 *   6. Add & LayerNorm
 */

'use strict';

const { add } = require('./matrix');
const { MultiHeadAttention, causalMask } = require('./attention');
const { FeedForward, LayerNorm } = require('./feedforward');

/**
 * Single Encoder Layer
 */
class EncoderLayer {
    /**
     * @param {number} dModel
     * @param {number} nHeads
     * @param {number} dFF
     */
    constructor(dModel, nHeads, dFF) {
        this.selfAttn = new MultiHeadAttention(dModel, nHeads);
        this.norm1 = new LayerNorm(dModel);
        this.ffn = new FeedForward(dModel, dFF);
        this.norm2 = new LayerNorm(dModel);
    }

    /**
     * @param {Float32Array[]} x         - [seqLen × dModel]
     * @param {number[][]|null} srcMask  - optional padding mask
     * @returns {Float32Array[]}          - [seqLen × dModel]
     */
    forward(x, srcMask = null) {
        // --- Sub-layer 1: Self-Attention ---
        const attnOut = this.selfAttn.forward(x, x, x, srcMask);
        // Residual + LayerNorm
        let out = this.norm1.forward(add(x, attnOut));

        // --- Sub-layer 2: Feed-Forward ---
        const ffnOut = this.ffn.forward(out);
        // Residual + LayerNorm
        out = this.norm2.forward(add(out, ffnOut));

        return out;
    }

    /**
     * Retrieve attention weights from last forward pass
     */
    getAttentionWeights() {
        return this.selfAttn.getAttentionWeights();
    }
}

/**
 * Full Encoder Stack (N × EncoderLayer)
 */
class Encoder {
    /**
     * @param {number} nLayers
     * @param {number} dModel
     * @param {number} nHeads
     * @param {number} dFF
     */
    constructor(nLayers, dModel, nHeads, dFF) {
        this.layers = Array.from(
            { length: nLayers },
            () => new EncoderLayer(dModel, nHeads, dFF)
        );
        this.norm = new LayerNorm(dModel); // final norm (some implementations add this)
    }

    /**
     * @param {Float32Array[]} x
     * @param {number[][]|null} srcMask
     * @returns {Float32Array[]}
     */
    forward(x, srcMask = null) {
        let out = x;
        for (const layer of this.layers) {
            out = layer.forward(out, srcMask);
        }
        return this.norm.forward(out);
    }

    /**
     * Get attention weights from each layer (last forward pass)
     */
    getAllAttentionWeights() {
        return this.layers.map(l => l.getAttentionWeights());
    }
}

// ─────────────────────────────────────────────────────────────────────────────

/**
 * Single Decoder Layer
 */
class DecoderLayer {
    /**
     * @param {number} dModel
     * @param {number} nHeads
     * @param {number} dFF
     */
    constructor(dModel, nHeads, dFF) {
        this.maskedSelfAttn = new MultiHeadAttention(dModel, nHeads); // causal self-attention
        this.norm1 = new LayerNorm(dModel);

        this.crossAttn = new MultiHeadAttention(dModel, nHeads); // encoder-decoder attention
        this.norm2 = new LayerNorm(dModel);

        this.ffn = new FeedForward(dModel, dFF);
        this.norm3 = new LayerNorm(dModel);
    }

    /**
     * @param {Float32Array[]} x           - decoder input [tgtLen × dModel]
     * @param {Float32Array[]} encOutput   - encoder output [srcLen × dModel]
     * @param {number[][]|null} tgtMask    - causal mask for decoder self-attention
     * @param {number[][]|null} srcMask    - optional encoder padding mask
     * @returns {Float32Array[]}
     */
    forward(x, encOutput, tgtMask = null, srcMask = null) {
        // --- Sub-layer 1: Masked Self-Attention ---
        const selfAttnOut = this.maskedSelfAttn.forward(x, x, x, tgtMask);
        let out = this.norm1.forward(add(x, selfAttnOut));

        // --- Sub-layer 2: Cross-Attention ---
        // Q = decoder hidden state, K & V = encoder output
        const crossAttnOut = this.crossAttn.forward(out, encOutput, encOutput, srcMask);
        out = this.norm2.forward(add(out, crossAttnOut));

        // --- Sub-layer 3: Feed-Forward ---
        const ffnOut = this.ffn.forward(out);
        out = this.norm3.forward(add(out, ffnOut));

        return out;
    }

    getSelfAttentionWeights() {
        return this.maskedSelfAttn.getAttentionWeights();
    }

    getCrossAttentionWeights() {
        return this.crossAttn.getAttentionWeights();
    }
}

/**
 * Full Decoder Stack (N × DecoderLayer)
 */
class Decoder {
    /**
     * @param {number} nLayers
     * @param {number} dModel
     * @param {number} nHeads
     * @param {number} dFF
     */
    constructor(nLayers, dModel, nHeads, dFF) {
        this.layers = Array.from(
            { length: nLayers },
            () => new DecoderLayer(dModel, nHeads, dFF)
        );
        this.norm = new LayerNorm(dModel);
    }

    /**
     * @param {Float32Array[]} x
     * @param {Float32Array[]} encOutput
     * @param {number[][]|null} tgtMask
     * @param {number[][]|null} srcMask
     * @returns {Float32Array[]}
     */
    forward(x, encOutput, tgtMask = null, srcMask = null) {
        let out = x;
        for (const layer of this.layers) {
            out = layer.forward(out, encOutput, tgtMask, srcMask);
        }
        return this.norm.forward(out);
    }

    getAllSelfAttentionWeights() {
        return this.layers.map(l => l.getSelfAttentionWeights());
    }

    getAllCrossAttentionWeights() {
        return this.layers.map(l => l.getCrossAttentionWeights());
    }
}

module.exports = { EncoderLayer, Encoder, DecoderLayer, Decoder };