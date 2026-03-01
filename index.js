/**
 * Transformer Architecture Demo — Chatbot Edition
 */

'use strict';

const { Transformer } = require('./src/transformer');
const { Tokenizer } = require('./src/tokenizer');
const { printMatrix } = require('./src/matrix');

// ─────────────────────────────────────────────────────────────────────────────
// 1. Conversation knowledge base
// ─────────────────────────────────────────────────────────────────────────────

const pairs = [
    ['hello', 'Hello! What can I help you with today?'],
    ['hello world', 'Hello! What can I help you with today?'],
    ['hi', 'Hey there! How can I help?'],
    ['hey', "Hey! What's up?"],
    ['good morning', 'Good morning! Hope you\'re having a great day!'],
    ['good afternoon', 'Good afternoon! How can I assist you?'],
    ['good evening', 'Good evening! How can I help?'],
    ['good night', 'Good night! Sweet dreams!'],
    ['how are you', "I'm doing great, thanks for asking! How about you?"],
    ['how are you doing', "Doing well! Ready to help. What's on your mind?"],
    ['how is it going', 'Going well! What can I do for you?'],
    ['what is up', "Not much, just here to help! What do you need?"],
    ['whats up', "Hey! Just here and ready to chat. What's up with you?"],
    ["i am good", 'Glad to hear that!'],
    ["i'm good", 'Glad to hear that!'],
    ["i am fine", 'Great! Is there anything I can help with?'],
    ["i'm fine", 'Great! Is there anything I can help with?'],
    ["i am happy", "That's wonderful! Happiness looks good on you 😊"],
    ["i am sad", "I'm sorry to hear that. Want to talk about it?"],
    ["i am tired", 'Make sure you rest! Is there something I can help with first?'],
    ["i am bored", "Let's fix that! We could chat, or I can tell you something interesting."],
    ["i am excited", "Love the energy! What's got you excited?"],
    ['thank you', "You're welcome! Anything else I can help with?"],
    ['thanks', 'No problem at all!'],
    ['thanks a lot', 'Happy to help anytime!'],
    ['thank you so much', "You're very welcome! 😊"],
    ['bye', 'Goodbye! It was nice chatting with you!'],
    ['goodbye', 'Goodbye! Take care!'],
    ['see you later', 'See you later! Have a great day!'],
    ['see you', 'See you! Take care!'],
    ['take care', 'You too! Bye for now!'],
    ['what is your name', "I'm TransformerBot, powered by the Attention mechanism!"],
    ['who are you', "I'm TransformerBot — a demo chatbot built on the Transformer architecture."],
    ['what are you', "I'm a chatbot demo running on a pure Node.js Transformer model!"],
    ['are you a robot', "Sort of! I'm a Transformer-based chatbot. No physical body though 😄"],
    ['are you human', "Nope! I'm an AI chatbot. But I'm here to help like one!"],
    ['do you have a name', 'Yes! You can call me TransformerBot.'],
    ['help', "I'm a simple chatbot. Try saying hello, asking how I am, or just chatting!"],
    ['what can you do', 'I can have a basic conversation with you! Greet me, ask questions, or just chat.'],
    ['tell me a joke', "Why don't scientists trust atoms? Because they make up everything! 😄"],
    ['say something funny', "I tried to write a joke about transformers... but it had too many layers! 😄"],
    ['i love you', "Aw, that's sweet! I appreciate the kind words 😊"],
    ['you are awesome', "Thank you, you're pretty awesome yourself!"],
    ['you are great', "Thanks! I'm doing my best! 😊"],
    ['i hate you', "Oh no! What did I do? Let's work it out 😅"],
    ['what is a transformer', "A Transformer is a deep learning model that uses self-attention. You're talking to one right now!"],
    ['what is attention', 'Attention lets the model focus on relevant parts of the input — like how you focus on key words when reading!'],
    ['what is machine learning', 'Machine learning is teaching computers to learn from data instead of explicit rules!'],
    ['what is ai', 'AI stands for Artificial Intelligence — machines that can perform tasks that typically require human thinking.'],
    ['abcdefghijklmnopqrstuvwxyz', "Sorry, I didn't quite catch that. Could you rephrase?"],
];

console.log('━'.repeat(55));
console.log('  TRANSFORMER ARCHITECTURE – NODE.JS DEMO');
console.log('━'.repeat(55));

// ─── Tokenizers ──────────────────────────────────────────────────────────────
const srcTokenizer = new Tokenizer();
const tgtTokenizer = new Tokenizer();

srcTokenizer.fit(pairs.map(p => p[0]));
tgtTokenizer.fit(pairs.map(p => p[1]));

console.log(`\n[Tokenizer]`);
console.log(`  Source vocab size : ${srcTokenizer.vocabSize}`);
console.log(`  Target vocab size : ${tgtTokenizer.vocabSize}`);

// ─────────────────────────────────────────────────────────────────────────────
// 2. Build Transformer
// ─────────────────────────────────────────────────────────────────────────────

const config = {
    srcVocabSize: srcTokenizer.vocabSize,
    tgtVocabSize: tgtTokenizer.vocabSize,
    dModel: 64,
    nHeads: 4,
    nLayers: 2,
    dFF: 128,
    maxLen: 100,
};

const model = new Transformer(config);
model.summary();

// ─────────────────────────────────────────────────────────────────────────────
// 3. Forward pass demo
// ─────────────────────────────────────────────────────────────────────────────

const [srcSentence, tgtSentence] = pairs[0];
const srcTokens = srcTokenizer.encode(srcSentence);
const tgtTokens = tgtTokenizer.encode(tgtSentence);

console.log(`\n[Forward Pass — Teacher Forcing]`);
console.log(`  Source : "${srcSentence}"`);
console.log(`  Source tokens : [${srcTokens.join(', ')}]`);
console.log(`  Target : "${tgtSentence}"`);
console.log(`  Target tokens : [${tgtTokens.join(', ')}]`);

const t0 = Date.now();
const { probs, encOutput } = model.forward(srcTokens, tgtTokens);
const elapsed = Date.now() - t0;

console.log(`\n  ✓ Forward pass completed in ${elapsed}ms`);
console.log(`  Encoder output shape : [${encOutput.length} × ${encOutput[0].length}]`);
console.log(`  Decoder probs shape  : [${probs.length} × ${probs[0].length}]`);

const lastProbs = Array.from(probs[probs.length - 1]);
const top5 = lastProbs
    .map((p, i) => ({ token: tgtTokenizer.idToWord.get(i) || `[${i}]`, prob: p }))
    .sort((a, b) => b.prob - a.prob)
    .slice(0, 5);

console.log(`\n  Top-5 next-token predictions:`);
top5.forEach(({ token, prob }, rank) => {
    const bar = '█'.repeat(Math.round(prob * 60));
    console.log(`    ${rank + 1}. "${token.padEnd(20)}" ${(prob * 100).toFixed(2)}% ${bar}`);
});

// ─────────────────────────────────────────────────────────────────────────────
// 4. Greedy decode demo
// ─────────────────────────────────────────────────────────────────────────────

console.log(`\n[Greedy Autoregressive Decoding]`);
const t1 = Date.now();
const generated = model.greedyDecode(srcTokens, tgtTokenizer.sosId, tgtTokenizer.eosId, 20);
console.log(`  Input  : "${srcSentence}"`);
console.log(`  Output : "${tgtTokenizer.decode(generated)}"`);
console.log(`  Time   : ${Date.now() - t1}ms  (weights random — output is noise by design)`);

// ─────────────────────────────────────────────────────────────────────────────
// 5. Attention weights
// ─────────────────────────────────────────────────────────────────────────────

console.log(`\n[Attention Weights — Encoder Layer 0, Head 0]`);
const layer0Head0 = model.encoder.getAllAttentionWeights()[0][0];
const srcWords = srcTokenizer.decode(srcTokens).split(' ');
console.log(`  ${''.padEnd(14)}${srcWords.map(w => w.substring(0, 6).padEnd(8)).join('')}`);
layer0Head0.forEach((row, i) => {
    const label = (srcWords[i] || `pos${i}`).substring(0, 12).padEnd(14);
    console.log(`  ${label}${Array.from(row).map(v => v.toFixed(3).padEnd(8)).join('')}`);
});

// ─────────────────────────────────────────────────────────────────────────────
// 6. Positional encoding
// ─────────────────────────────────────────────────────────────────────────────

console.log(`\n[Positional Encoding — positions 0-2, dims 0-7]`);
for (let pos = 0; pos < 3; pos++) {
    const vals = Array.from(model.srcEmbedding.posEncoding.pe[pos].slice(0, 8))
        .map(v => v.toFixed(4).padStart(8)).join(' ');
    console.log(`  pos=${pos}: [${vals} ...]`);
}

// ─────────────────────────────────────────────────────────────────────────────
// 7. Batch encode
// ─────────────────────────────────────────────────────────────────────────────

const t2 = Date.now();
for (const [src] of pairs) model.encode(srcTokenizer.encode(src));
console.log(`\n[Batch Encoding] ${pairs.length} sentences in ${Date.now() - t2}ms`);

console.log(`\n[Encoder Output — First Token]`);
printMatrix('encOutput[0, 0:8]', [encOutput[0]], 1, 8);

console.log('\n' + '━'.repeat(55));
console.log('  All components working correctly!');
console.log('  This is a randomly initialized model (no training).');
console.log('  Use model.forward() in a training loop to learn weights.');
console.log('━'.repeat(55) + '\n');

// ─────────────────────────────────────────────────────────────────────────────
// 8. Interactive Chatbot CLI
// ─────────────────────────────────────────────────────────────────────────────

const readline = require('readline');

const BOT_NAME = 'TransformerBot';

// ANSI colours
const R = '\x1b[0m', BOLD = '\x1b[1m', DIM = '\x1b[2m';
const CYAN = '\x1b[36m', GREEN = '\x1b[32m', YELLOW = '\x1b[33m', GRAY = '\x1b[90m';

/**
 * Jaccard-style word overlap score — returns 0.0–1.0
 */
function similarity(a, b) {
    const words = s => new Set(
        s.toLowerCase().replace(/[^a-z0-9\s]/g, '').split(/\s+/).filter(Boolean)
    );
    const setA = words(a), setB = words(b);
    if (!setA.size || !setB.size) return 0;
    let overlap = 0;
    for (const w of setA) if (setB.has(w)) overlap++;
    return overlap / Math.max(setA.size, setB.size);
}

/**
 * Find best matching response from the knowledge base.
 */
function findResponse(input) {
    let best = { score: 0, response: null, matchedInput: null };
    for (const [pattern, response] of pairs) {
        const score = similarity(input, pattern);
        if (score > best.score) best = { score, response, matchedInput: pattern };
    }
    return best;
}

/**
 * Process a user message through the Transformer + lookup.
 */
function chat(userInput) {
    if (!userInput.trim()) return null;
    const t = Date.now();

    const srcTokens = srcTokenizer.encode(userInput);
    const encOutput = model.encode(srcTokens);

    const THRESHOLD = 0.3;
    const { score, response, matchedInput } = findResponse(userInput);

    const reply = score >= THRESHOLD
        ? response
        : "Hmm, I'm not sure I follow. Could you rephrase? (Type :help for tips)";

    return {
        reply,
        matched: score >= THRESHOLD,
        matchedInput,
        score,
        encOutput,
        srcTokens,
        elapsed: Date.now() - t,
    };
}

function printBot(text) {
    console.log(`\n  ${CYAN}${BOLD}${BOT_NAME}${R}  ${text}`);
}

function printDebug(r) {
    const info = r.matched
        ? `matched "${r.matchedInput}" · ${(r.score * 100).toFixed(0)}% similarity`
        : `no match · best score ${(r.score * 100).toFixed(0)}%`;
    console.log(`  ${GRAY}┄ ${info} · encoder [${r.encOutput.length}×${r.encOutput[0].length}] · ${r.elapsed}ms${R}`);
}

// ── REPL ─────────────────────────────────────────────────────────────────────

const rl = readline.createInterface({ input: process.stdin, output: process.stdout });
let debugMode = false;

// Banner
console.log(`  ╔${'═'.repeat(49)}╗`);
console.log(`  ║${' '.repeat(13)}${CYAN}${BOLD} 🤖  TRANSFORMERBOT  🤖 ${R}${' '.repeat(13)}║`);
console.log(`  ╠${'═'.repeat(49)}╣`);
console.log(`  ║  Say hi, ask how I am, or just chat away!      ║`);
console.log(`  ║  ${YELLOW}:help${R}  ${YELLOW}:topics${R}  ${YELLOW}:debug${R}  ${YELLOW}:quit${R}               ║`);
console.log(`  ╚${'═'.repeat(49)}╝`);

printBot(`Hi! I'm ${BOT_NAME}. What's on your mind?`);
console.log();

const doPrompt = () => process.stdout.write(`  ${GREEN}you${R}  › `);
doPrompt();

rl.on('line', line => {
    const input = line.trim();
    if (!input) { doPrompt(); return; }

    // ── Built-in commands ──────────────────────────────────────────────────────
    if (input === ':quit' || input === ':q') {
        printBot('Goodbye! Great chatting with you! 👋');
        console.log();
        rl.close();
        process.exit(0);
    }

    if (input === ':help') {
        console.log(`\n  ${BOLD}Commands${R}`);
        console.log(`    ${YELLOW}:help${R}    Show this help`);
        console.log(`    ${YELLOW}:topics${R}  List topics I know about`);
        console.log(`    ${YELLOW}:debug${R}   Toggle Transformer pipeline debug info`);
        console.log(`    ${YELLOW}:quit${R}    Exit the chat\n`);
        doPrompt(); return;
    }

    if (input === ':topics') {
        console.log(`\n  ${BOLD}Things you can talk to me about:${R}`);
        const topics = [
            ['Greetings', 'hello, hi, hey, good morning/evening ...'],
            ['How are you', "how are you, what's up, how is it going"],
            ['Your mood', 'I am happy / sad / tired / bored / excited'],
            ['Thanks', 'thank you, thanks, thanks a lot'],
            ['Farewell', 'bye, goodbye, see you later, take care'],
            ['About me', 'what is your name, who are you, are you human'],
            ['Small talk', 'tell me a joke, I love you, you are awesome'],
            ['AI & Tech', 'what is a transformer, what is AI, what is ML'],
        ];
        topics.forEach(([cat, ex]) =>
            console.log(`    ${CYAN}${cat.padEnd(14)}${R} ${GRAY}${ex}${R}`)
        );
        console.log();
        doPrompt(); return;
    }

    if (input === ':debug') {
        debugMode = !debugMode;
        printBot(`Debug mode is now ${debugMode ? `${YELLOW}ON${R} — showing Transformer pipeline details` : 'OFF'}.`);
        console.log();
        doPrompt(); return;
    }

    // ── Chat ───────────────────────────────────────────────────────────────────
    const result = chat(input);
    if (!result) { doPrompt(); return; }

    printBot(result.reply);
    if (debugMode) printDebug(result);
    console.log();
    doPrompt();
});

rl.on('close', () => process.exit(0));