/**
 * Matrix utility library for Transformer operations
 * All matrices are represented as Float32Array[] (array of rows)
 */

'use strict';

/**
 * Create a matrix of given shape, filled with zeros
 */
function zeros(rows, cols) {
    return Array.from({ length: rows }, () => new Float32Array(cols));
}

/**
 * Create a matrix filled with a scalar value
 */
function full(rows, cols, value) {
    return Array.from({ length: rows }, () => new Float32Array(cols).fill(value));
}

/**
 * Create an identity matrix
 */
function eye(n) {
    const m = zeros(n, n);
    for (let i = 0; i < n; i++) m[i][i] = 1;
    return m;
}

/**
 * Xavier / Glorot uniform initialization
 */
function xavierUniform(rows, cols) {
    const limit = Math.sqrt(6.0 / (rows + cols));
    return Array.from({ length: rows }, () =>
        Float32Array.from({ length: cols }, () => (Math.random() * 2 - 1) * limit)
    );
}

/**
 * Matrix multiply: A [m×k] × B [k×n] → [m×n]
 */
function matmul(A, B) {
    const m = A.length;
    const k = A[0].length;
    const n = B[0].length;
    const C = zeros(m, n);
    for (let i = 0; i < m; i++) {
        for (let p = 0; p < k; p++) {
            const a = A[i][p];
            if (a === 0) continue;
            for (let j = 0; j < n; j++) {
                C[i][j] += a * B[p][j];
            }
        }
    }
    return C;
}

/**
 * Transpose a matrix
 */
function transpose(A) {
    const rows = A.length, cols = A[0].length;
    const T = zeros(cols, rows);
    for (let i = 0; i < rows; i++)
        for (let j = 0; j < cols; j++)
            T[j][i] = A[i][j];
    return T;
}

/**
 * Element-wise add two matrices of same shape
 */
function add(A, B) {
    return A.map((row, i) => Float32Array.from(row.map((v, j) => v + B[i][j])));
}

/**
 * Scale all elements by scalar
 */
function scale(A, s) {
    return A.map(row => Float32Array.from(row.map(v => v * s)));
}

/**
 * Softmax over last dimension (each row)
 */
function softmax(A) {
    return A.map(row => {
        const max = Math.max(...row);
        const exps = Float32Array.from(row.map(v => Math.exp(v - max)));
        const sum = exps.reduce((a, b) => a + b, 0);
        return Float32Array.from(exps.map(v => v / sum));
    });
}

/**
 * ReLU activation
 */
function relu(A) {
    return A.map(row => Float32Array.from(row.map(v => Math.max(0, v))));
}

/**
 * Layer Normalization over last dimension
 * For each row: normalize to zero-mean, unit-variance, then scale+shift
 */
function layerNorm(X, gamma, beta, eps = 1e-6) {
    return X.map((row, i) => {
        const mean = row.reduce((a, b) => a + b, 0) / row.length;
        const variance = row.reduce((a, b) => a + (b - mean) ** 2, 0) / row.length;
        const std = Math.sqrt(variance + eps);
        return Float32Array.from(row.map((v, j) => {
            const normalized = (v - mean) / std;
            return gamma[j] * normalized + beta[j];
        }));
    });
}

/**
 * Apply a bias vector to each row of a matrix
 */
function addBias(A, bias) {
    return A.map(row => Float32Array.from(row.map((v, j) => v + bias[j])));
}

/**
 * Concatenate matrices horizontally: [A | B] along axis=1
 */
function concatCols(...matrices) {
    const rows = matrices[0].length;
    const totalCols = matrices.reduce((s, m) => s + m[0].length, 0);
    const result = zeros(rows, totalCols);
    for (let i = 0; i < rows; i++) {
        let offset = 0;
        for (const m of matrices) {
            for (let j = 0; j < m[0].length; j++) {
                result[i][offset + j] = m[i][j];
            }
            offset += m[0].length;
        }
    }
    return result;
}

/**
 * Slice columns from a matrix
 */
function sliceCols(A, start, end) {
    return A.map(row => row.slice(start, end));
}

/**
 * Print a matrix in readable format (for debugging)
 */
function printMatrix(name, M, maxRows = 4, maxCols = 6) {
    const rows = Math.min(M.length, maxRows);
    const cols = Math.min(M[0].length, maxCols);
    console.log(`\n── ${name} [${M.length}×${M[0].length}] ──`);
    for (let i = 0; i < rows; i++) {
        const vals = Array.from(M[i].slice(0, cols)).map(v => v.toFixed(4).padStart(9));
        const ellipsis = M[0].length > maxCols ? ' ...' : '';
        console.log(`  [${vals.join(', ')}${ellipsis}]`);
    }
    if (M.length > maxRows) console.log(`  ... (${M.length - maxRows} more rows)`);
}

module.exports = {
    zeros, full, eye, xavierUniform,
    matmul, transpose, add, scale,
    softmax, relu, layerNorm, addBias,
    concatCols, sliceCols, printMatrix
};