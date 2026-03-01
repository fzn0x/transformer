# Transformer Architecture in Node.js

Pure JavaScript implementation of the Transformer from **"Attention Is All You Need"** (Vaswani et al., 2017).  
No ML frameworks — every operation is built from scratch using typed arrays.

## Files

```
transformer/
├── index.js                  ← Demo / entry point
└── src/
    ├── matrix.js             ← Matrix math (matmul, softmax, layerNorm, ...)
    ├── embedding.js          ← Token Embedding + Positional Encoding
    ├── attention.js          ← Scaled Dot-Product + Multi-Head Attention
    ├── feedforward.js        ← Feed-Forward Network + LayerNorm
    ├── encoder_decoder.js    ← Encoder & Decoder layers + stacks
    ├── transformer.js        ← Full model (encode, decode, greedyDecode)
    └── tokenizer.js          ← Simple word-level tokenizer
```

## Quick Start

```bash
node index.js
```

## Usage

```js
const { Transformer } = require("./src/transformer");
const { Tokenizer } = require("./src/tokenizer");

// Build tokenizer
const srcTok = new Tokenizer().fit(["Hello world"]);
const tgtTok = new Tokenizer().fit(["Bonjour le monde"]);

// Create model
const model = new Transformer({
  srcVocabSize: srcTok.vocabSize,
  tgtVocabSize: tgtTok.vocabSize,
  dModel: 512,
  nHeads: 8,
  nLayers: 6,
  dFF: 2048,
});

model.summary();

// Encode source
const srcTokens = srcTok.encode("Hello world");
const encOutput = model.encode(srcTokens);

// Teacher-forcing forward pass (training)
const tgtTokens = tgtTok.encode("Bonjour le monde");
const { probs } = model.forward(srcTokens, tgtTokens);

// Greedy decoding (inference)
const generated = model.greedyDecode(srcTokens, tgtTok.sosId, tgtTok.eosId, 20);
console.log(tgtTok.decode(generated));
```

## Architecture Details

| Hyperparameter | Base Model |
| -------------- | ---------- |
| `dModel`       | 512        |
| `nHeads`       | 8          |
| `d_k = d_v`    | 64         |
| `nLayers`      | 6          |
| `dFF`          | 2048       |
| Parameters     | ~65M       |

### Key Equations

**Scaled Dot-Product Attention:**

```
Attention(Q, K, V) = softmax(QK^T / √d_k) · V
```

**Multi-Head Attention:**

```
MultiHead(Q, K, V) = Concat(head_1, ..., head_h) · W_O
head_i = Attention(QW_Q_i, KW_K_i, VW_V_i)
```

**Positional Encoding:**

```
PE(pos, 2i)   = sin(pos / 10000^(2i / d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))
```

**Feed-Forward Network:**

```
FFN(x) = max(0, xW_1 + b_1)W_2 + b_2
```

**Add & LayerNorm:**

```
output = LayerNorm(x + Sublayer(x))
```

## Training

This implementation includes the full forward pass. To train:

1. Implement cross-entropy loss on `model.forward(src, tgt).probs`
2. Compute gradients (manual backprop or use a framework like `tinygrad`)
3. Update weights with Adam optimizer (β₁=0.9, β₂=0.98, ε=1e-9, with warmup schedule)
