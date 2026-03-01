/**
 * Feed-Forward Network (FFN) and Layer Normalization
 *
 * FFN: two linear layers with ReLU activation
 *   FFN(x) = max(0, x·W1 + b1)·W2 + b2
 *
 * LayerNorm: normalize over feature dimension, then scale+shift
 *   y = (x - mean) / sqrt(var + eps) * gamma + beta
 */

'use strict';

const { xavierUniform, matmul, relu, layerNorm, addBias } = require('./matrix');

/**
 * Position-wise Feed-Forward Network
 *
 * Applied identically to each position independently.
 * dFF is typically 4× dModel (e.g. 512 → 2048 → 512).
 */
class FeedForward {
    /**
     * @param {number} dModel  - input/output dimension
     * @param {number} dFF     - inner (hidden) dimension
     */
    constructor(dModel, dFF) {
        this.dModel = dModel;
        this.dFF = dFF;

        // W1: [dModel × dFF], W2: [dFF × dModel]
        this.W1 = xavierUniform(dModel, dFF);
        this.W2 = xavierUniform(dFF, dModel);

        this.b1 = new Float32Array(dFF);
        this.b2 = new Float32Array(dModel);
    }

    /**
     * @param {Float32Array[]} x  - [seqLen × dModel]
     * @returns {Float32Array[]}  - [seqLen × dModel]
     */
    forward(x) {
        // x → [seqLen × dFF]
        let h = addBias(matmul(x, this.W1), this.b1);
        // Apply ReLU activation
        h = relu(h);
        // h → [seqLen × dModel]
        const out = addBias(matmul(h, this.W2), this.b2);
        return out;
    }
}

/**
 * Layer Normalization
 *
 * Learnable parameters gamma (scale) and beta (shift),
 * both initialized to ones and zeros respectively.
 */
class LayerNorm {
    /**
     * @param {number} dModel
     * @param {number} eps  - small constant for numerical stability
     */
    constructor(dModel, eps = 1e-6) {
        this.dModel = dModel;
        this.eps = eps;
        // gamma (scale) initialized to 1, beta (shift) to 0
        this.gamma = new Float32Array(dModel).fill(1.0);
        this.beta = new Float32Array(dModel).fill(0.0);
    }

    /**
     * @param {Float32Array[]} x  - [seqLen × dModel]
     * @returns {Float32Array[]}
     */
    forward(x) {
        return layerNorm(x, this.gamma, this.beta, this.eps);
    }
}

module.exports = { FeedForward, LayerNorm };