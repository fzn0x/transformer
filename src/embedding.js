/**
 * Embedding Layer + Positional Encoding
 *
 * Converts token IDs into dense vectors and injects position information
 * using the sinusoidal encoding from "Attention Is All You Need" (2017).
 */

'use strict';

const { zeros, xavierUniform, add, scale } = require('./matrix');

class Embedding {
    /**
     * @param {number} vocabSize  - total vocabulary size
     * @param {number} dModel     - embedding dimension
     */
    constructor(vocabSize, dModel) {
        this.vocabSize = vocabSize;
        this.dModel = dModel;
        // Weight matrix: [vocabSize × dModel]
        this.weight = xavierUniform(vocabSize, dModel);
    }

    /**
     * Look up embeddings for a sequence of token IDs
     * @param {number[]} tokenIds
     * @returns {Float32Array[]}  shape [seqLen × dModel]
     */
    forward(tokenIds) {
        return tokenIds.map(id => {
            if (id < 0 || id >= this.vocabSize) {
                throw new RangeError(`Token ID ${id} out of range [0, ${this.vocabSize})`);
            }
            return this.weight[id].slice(); // copy the row
        });
    }
}

/**
 * Sinusoidal Positional Encoding
 *
 * PE(pos, 2i)   = sin(pos / 10000^(2i / dModel))
 * PE(pos, 2i+1) = cos(pos / 10000^(2i / dModel))
 *
 * This encoding is fixed (not learned) and can be cached.
 */
class PositionalEncoding {
    /**
     * @param {number} dModel    - model dimension
     * @param {number} maxLen    - maximum sequence length to pre-compute
     */
    constructor(dModel, maxLen = 5000) {
        this.dModel = dModel;
        this.maxLen = maxLen;
        this.pe = this._build(maxLen, dModel);
    }

    _build(maxLen, dModel) {
        const pe = zeros(maxLen, dModel);
        for (let pos = 0; pos < maxLen; pos++) {
            for (let i = 0; i < dModel; i += 2) {
                const angle = pos / Math.pow(10000, i / dModel);
                pe[pos][i] = Math.sin(angle); // even index
                if (i + 1 < dModel)
                    pe[pos][i + 1] = Math.cos(angle); // odd index
            }
        }
        return pe;
    }

    /**
     * Add positional encoding to input embeddings
     * @param {Float32Array[]} x  - shape [seqLen × dModel]
     * @returns {Float32Array[]}  - same shape, with PE added
     */
    forward(x) {
        const seqLen = x.length;
        if (seqLen > this.maxLen) {
            throw new RangeError(`Sequence length ${seqLen} exceeds maxLen ${this.maxLen}`);
        }
        const peSlice = this.pe.slice(0, seqLen);
        return add(x, peSlice);
    }
}

/**
 * Combined Input Processor:
 * tokens → Embedding (scaled by √dModel) → + Positional Encoding
 */
class TokenEmbedding {
    /**
     * @param {number} vocabSize
     * @param {number} dModel
     * @param {number} maxLen
     */
    constructor(vocabSize, dModel, maxLen = 5000) {
        this.dModel = dModel;
        this.embedding = new Embedding(vocabSize, dModel);
        this.posEncoding = new PositionalEncoding(dModel, maxLen);
        this.scale = Math.sqrt(dModel); // scale factor from paper
    }

    /**
     * @param {number[]} tokenIds
     * @returns {Float32Array[]}
     */
    forward(tokenIds) {
        // 1. Embed tokens
        let x = this.embedding.forward(tokenIds);
        // 2. Scale by √d_model (as in paper)
        x = scale(x, this.scale);
        // 3. Add positional encoding
        x = this.posEncoding.forward(x);
        return x;
    }
}

module.exports = { Embedding, PositionalEncoding, TokenEmbedding };