/**
 * Multi-Head Attention
 *
 * Implements the attention mechanism from "Attention Is All You Need":
 *
 *   Attention(Q, K, V) = softmax(QK^T / √d_k) · V
 *
 *   MultiHead(Q, K, V) = Concat(head_1, ..., head_h) · W_O
 *   where head_i = Attention(Q·W_Q_i, K·W_K_i, V·W_V_i)
 */

'use strict';

const {
    zeros, xavierUniform,
    matmul, transpose, add, scale,
    softmax, addBias, concatCols, sliceCols
} = require('./matrix');

/**
 * Scaled Dot-Product Attention
 *
 * @param {Float32Array[]} Q        - Queries  [seqLen × d_k]
 * @param {Float32Array[]} K        - Keys     [seqLen × d_k]
 * @param {Float32Array[]} V        - Values   [seqLen × d_v]
 * @param {Float32Array[]|null} mask - Optional causal mask [seqLen × seqLen]
 * @returns {{ output: Float32Array[], weights: Float32Array[] }}
 */
function scaledDotProductAttention(Q, K, V, mask = null) {
    const dK = Q[0].length;
    const scaleFactor = 1.0 / Math.sqrt(dK);

    // scores = Q @ K^T / √d_k
    let scores = matmul(Q, transpose(K));
    scores = scale(scores, scaleFactor);

    // Apply mask (set future positions to -Infinity for causal attention)
    if (mask !== null) {
        scores = scores.map((row, i) =>
            Float32Array.from(row.map((v, j) => (mask[i][j] === 0 ? -Infinity : v)))
        );
    }

    // Attention weights via softmax
    const weights = softmax(scores);

    // Output = weights @ V
    const output = matmul(weights, V);

    return { output, weights };
}

/**
 * Build a causal (look-ahead) mask for decoder self-attention.
 * mask[i][j] = 1 if position i can attend to position j (j <= i)
 *              0 otherwise (masked out)
 *
 * @param {number} seqLen
 * @returns {number[][]}
 */
function causalMask(seqLen) {
    return Array.from({ length: seqLen }, (_, i) =>
        Array.from({ length: seqLen }, (_, j) => (j <= i ? 1 : 0))
    );
}

/**
 * Multi-Head Attention Layer
 */
class MultiHeadAttention {
    /**
     * @param {number} dModel  - model dimension (e.g. 512)
     * @param {number} nHeads  - number of attention heads (e.g. 8)
     */
    constructor(dModel, nHeads) {
        if (dModel % nHeads !== 0) {
            throw new Error(`dModel (${dModel}) must be divisible by nHeads (${nHeads})`);
        }

        this.dModel = dModel;
        this.nHeads = nHeads;
        this.dK = dModel / nHeads; // dimension per head
        this.dV = dModel / nHeads;

        // Weight matrices for linear projections of Q, K, V per head
        // For efficiency: single large projection then split, equivalent to separate per-head projections
        this.W_Q = xavierUniform(dModel, dModel); // [dModel × dModel]
        this.W_K = xavierUniform(dModel, dModel);
        this.W_V = xavierUniform(dModel, dModel);
        this.W_O = xavierUniform(dModel, dModel); // output projection

        // Biases
        this.b_Q = new Float32Array(dModel);
        this.b_K = new Float32Array(dModel);
        this.b_V = new Float32Array(dModel);
        this.b_O = new Float32Array(dModel);

        // Store last attention weights for visualization
        this.lastWeights = null;
    }

    /**
     * Forward pass
     *
     * @param {Float32Array[]} query   - [seqLen × dModel]
     * @param {Float32Array[]} key     - [srcLen × dModel]  (same as query for self-attention)
     * @param {Float32Array[]} value   - [srcLen × dModel]
     * @param {number[][]|null} mask   - optional causal mask
     * @returns {Float32Array[]}       - [seqLen × dModel]
     */
    forward(query, key, value, mask = null) {
        const seqLen = query.length;
        const srcLen = key.length;

        // --- Linear Projections ---
        // Q: [seqLen × dModel], K: [srcLen × dModel], V: [srcLen × dModel]
        const Q = addBias(matmul(query, this.W_Q), this.b_Q);
        const K = addBias(matmul(key, this.W_K), this.b_K);
        const V = addBias(matmul(value, this.W_V), this.b_V);

        // --- Split into heads and compute attention in parallel ---
        const headOutputs = [];
        this.lastWeights = [];

        for (let h = 0; h < this.nHeads; h++) {
            const start = h * this.dK;
            const end = start + this.dK;

            // Extract this head's slice: [seqLen × dK]
            const Q_h = sliceCols(Q, start, end);
            const K_h = sliceCols(K, start, end);
            const V_h = sliceCols(V, start, end); // [srcLen × dV]

            const { output, weights } = scaledDotProductAttention(Q_h, K_h, V_h, mask);
            headOutputs.push(output);
            this.lastWeights.push(weights);
        }

        // --- Concatenate heads ---
        const concat = concatCols(...headOutputs); // [seqLen × dModel]

        // --- Final output projection ---
        const out = addBias(matmul(concat, this.W_O), this.b_O);
        return out;
    }

    /**
     * Return attention weights from the last forward pass
     * @returns {Float32Array[][]} - [nHeads][seqLen × srcLen]
     */
    getAttentionWeights() {
        return this.lastWeights;
    }
}

module.exports = { MultiHeadAttention, scaledDotProductAttention, causalMask };