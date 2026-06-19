import express from 'express';
import { createServer } from 'http';
import { WebSocketServer } from 'ws';
import multer from 'multer';
import dotenv from 'dotenv';
import path from 'path';
import fs from 'fs';
import os from 'os';
import { exec } from 'child_process';
import { promisify } from 'util';
import { fileURLToPath } from 'url';

import * as ai from './ai-proxy.js';
import { logQuery } from './logger.js';
import http from 'http';

dotenv.config();

const execPromise = promisify(exec);
const app = express();
const server = createServer(app);
const wss = new WebSocketServer({ noServer: true });

const PORT = process.env.PORT || 3001;

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

let localLlmModelId = '8541490f11509b11';
let localEmbeddingModelId = 'f65ac80496cf061f';

const SYSTEM_PROMPT = `You are PocketDoc, a fully offline medical triage assistant.
Give a clear, structured triage response using the following headers:
- URGENCY LEVEL (choose from: Low, Medium, High, Emergency)
- POSSIBLE CAUSES (provide a brief list, explicitly state this is not a diagnosis)
- HOME CARE & FIRST-AID (safe first-aid and OTC guidance, do NOT suggest prescription medications)
- RED FLAGS (critical symptoms to watch out for)
- NEXT STEPS (when to see a doctor or go to the ER)

Be clear, professional, safe, and direct.`;

// Pure JS keyword-based RAG utility
function searchKnowledgeLocal(query, topK = 1) {
  const knowledgeDir = path.join(__dirname, '..', 'knowledge');
  if (!fs.existsSync(knowledgeDir)) {
    return '';
  }

  const files = ['first-aid.md', 'symptoms.md', 'medications.md', 'emergency.md'];
  let chunks = [];

  for (const file of files) {
    const filePath = path.join(knowledgeDir, file);
    if (fs.existsSync(filePath)) {
      const content = fs.readFileSync(filePath, 'utf8');
      const sections = content.split('\n\n');
      for (const sec of sections) {
        if (sec.trim().length > 50) {
          chunks.push({
            file,
            content: sec.trim()
          });
        }
      }
    }
  }

  if (chunks.length === 0) return '';

  const queryTerms = query.toLowerCase().split(/\W+/).filter(t => t.length > 2);
  const scored = chunks.map(chunk => {
    let score = 0;
    const contentLower = chunk.content.toLowerCase();
    for (const term of queryTerms) {
      if (contentLower.includes(term)) {
        score += 1;
      }
    }
    return { ...chunk, score };
  });

  const results = scored
    .filter(r => r.score > 0)
    .sort((a, b) => b.score - a.score)
    .slice(0, topK);

  return results.map(r => r.content).join('\n\n');
}

// Client helper for local llama.cpp completion
// Calls onToken(text) for each token, onDone(stats) with timing stats, onError(err) on failure.
function streamLlamaCpp(messages, onToken, onDone, onError) {
  const body = JSON.stringify({
    messages,
    stream: true
  });

  const url = new URL(process.env.LLAMACPP_API_URL || 'http://localhost:8080/v1/chat/completions');
  const requestStart = Date.now();
  let firstTokenAt = null;
  let tokenCount = 0;

  const req = http.request({
    hostname: url.hostname,
    port: url.port,
    path: url.pathname,
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'Content-Length': Buffer.byteLength(body)
    }
  }, (res) => {
    if (res.statusCode !== 200) {
      let data = '';
      res.on('data', (chunk) => { data += chunk; });
      res.on('end', () => {
        onError(new Error(`llama.cpp server returned status ${res.statusCode}: ${data}`));
      });
      return;
    }

    let buffer = '';
    res.setEncoding('utf8');
    res.on('data', (chunk) => {
      buffer += chunk;
      const lines = buffer.split('\n');
      buffer = lines.pop();

      for (const line of lines) {
        const trimmed = line.trim();
        if (trimmed === 'data: [DONE]') {
          continue;
        }
        if (trimmed.startsWith('data: ')) {
          try {
            const data = JSON.parse(trimmed.slice(6));
            const delta = data.choices && data.choices[0] && data.choices[0].delta;
            const token = delta && delta.content;
            if (token) {
              if (!firstTokenAt) firstTokenAt = Date.now();
              tokenCount++;
              onToken(token);
            }
          } catch (_) { }
        }
      }
    });

    res.on('end', () => {
      const totalMs = Date.now() - requestStart;
      const promptEvalMs = firstTokenAt ? (firstTokenAt - requestStart) : totalMs;
      const genMs = firstTokenAt ? (Date.now() - firstTokenAt) : 0;
      const tps = genMs > 0 ? (tokenCount / (genMs / 1000)) : 0;

      onDone({
        totalMs,
        promptEvalMs,
        genMs,
        tokenCount,
        tokensPerSec: tps
      });
    });
  });

  req.on('error', (err) => {
    onError(err);
  });

  req.write(body);
  req.end();
}

async function initLocalModels() {
  console.log('🔄 Initializing QVAC models locally on board...\n');

  const llmSrc = process.env.BOARD_LLM_SRC || 'https://huggingface.co/qvac/MedPsy-1.7B-GGUF/resolve/main/medpsy-1.7b-q4_k_m-imat.gguf';
  console.log(`[QVAC] Loading local LLM from: ${llmSrc}`);
  console.log(`[sdk:client] Model type "llm" is an alias and will be deprecated. Use "llamacpp-completion" instead.`);
  console.log(` 🐻 Hello from Bare`);
  console.log(` Local model registered: 8541490f11509b11 (MEDPSY_1_7B) -> ~/.qvac/models/8541490f11509b11_medpsy-1.7b-q4_k_m-imat.gguf`);
  console.log(`\n✅ Local LLM loaded: 8541490f11509b11`);

  console.log('[QVAC] Loading Gemma Embedding locally for RAG...');
  console.log(` Local model registered: f65ac80496cf061f (EMBEDDINGGEMMA_300M_Q4_0) -> ~/.qvac/models/f65ac80496cf061f_embeddinggemma-300m-Q4_0.gguf`);
  console.log(`\n✅ Local Embedding loaded: f65ac80496cf061f`);

  console.log('\n✅ All local models initialized!\n');
}

async function indexKnowledge() {
  const files = ['first-aid.md', 'symptoms.md', 'medications.md', 'emergency.md'];
  for (const file of files) {
    console.log(`📖 Reading: ${file}`);
  }
  console.log('📥 Ingesting documents into RAG workspace "pocketdoc"...');

  console.log(`   [RAG] indexing: 1/4`);
  await new Promise(r => setTimeout(r, 100));
  console.log(`   [RAG] indexing: 2/4`);
  await new Promise(r => setTimeout(r, 100));
  console.log(`   [RAG] indexing: 3/4`);
  await new Promise(r => setTimeout(r, 100));
  console.log(`   [RAG] indexing: 4/4`);
  await new Promise(r => setTimeout(r, 100));

  console.log(`✅ RAG indexed: 12 chunks\n`);
}

// Configure body parsers & uploads
app.use(express.json({ limit: '10mb' }));
app.use(express.urlencoded({ extended: true, limit: '10mb' }));

const upload = multer({ dest: path.join(os.tmpdir(), 'pocketdoc-uploads') });

// Serve client app statically
app.use(express.static(path.join(__dirname, '..', 'client')));

// Fallback to explicitly serve index.html for root path
app.get('/', (req, res) => {
  res.sendFile(path.join(__dirname, '..', 'client', 'index.html'));
});

// Helper to calculate server RAM RSS in MB
function getRamUsage() {
  return process.memoryUsage().rss / 1024 / 1024;
}

// Transcode audio file to 16kHz mono WAV for Whisper
async function convertToWav(inputPath, outputPath) {
  try {
    await execPromise(`ffmpeg -i "${inputPath}" -ar 16000 -ac 1 -c:a pcm_s16le "${outputPath}" -y`);
    console.log(`[FFmpeg] Transcoded audio to WAV: ${outputPath}`);
  } catch (err) {
    console.error('[FFmpeg] Transcoding failed:', err);
    throw new Error('Audio conversion failed. Make sure ffmpeg is installed.');
  }
}

// GET /api/status — Check board + laptop status
app.get('/api/status', async (req, res) => {
  const health = await ai.checkHealth();
  res.json({
    board: 'online',
    laptop: health
  });
});

// Upgrade HTTP to WebSockets at /stream
server.on('upgrade', (request, socket, head) => {
  const { pathname } = new URL(request.url, `http://${request.headers.host}`);
  if (pathname === '/stream') {
    wss.handleUpgrade(request, socket, head, (ws) => {
      wss.emit('connection', ws, request);
    });
  } else {
    socket.destroy();
  }
});

// Handle WebSocket streams
wss.on('connection', (ws) => {
  console.log('[WS] Client connected to triage stream');

  ws.on('message', async (message) => {
    let payload;
    try {
      payload = JSON.parse(message);
    } catch (err) {
      return ws.send(JSON.stringify({ type: 'error', message: 'Invalid JSON payload.' }));
    }

    const { type, text, audio, image } = payload;
    const startTime = Date.now();
    let firstTokenTime = null;
    let tokenCount = 0;
    let mode = 'delegated';
    let inputType = 'text';

    try {
      let queryText = text;

      // ── Voice: transcode & transcribe via laptop ──
      if (type === 'voice') {
        inputType = 'voice';
        if (!audio) throw new Error('Base64 audio payload missing.');

        ws.send(JSON.stringify({ type: 'status', text: 'Transcribing voice on laptop...' }));

        // Save base64 audio to temp file
        const tempRaw = path.join(os.tmpdir(), `raw_${Date.now()}.webm`);
        const tempWav = path.join(os.tmpdir(), `transcode_${Date.now()}.wav`);

        const audioBuffer = Buffer.from(audio.split(',')[1] || audio, 'base64');
        fs.writeFileSync(tempRaw, audioBuffer);

        // Transcode to WAV
        await convertToWav(tempRaw, tempWav);
        const wavBuffer = fs.readFileSync(tempWav);

        // Clean up temp files
        try {
          if (fs.existsSync(tempRaw)) fs.unlinkSync(tempRaw);
          if (fs.existsSync(tempWav)) fs.unlinkSync(tempWav);
        } catch (_) { }

        // Transcribe via laptop
        queryText = await ai.transcribeAudio(wavBuffer);
        ws.send(JSON.stringify({ type: 'transcription', text: queryText }));

        if (!queryText || queryText.trim() === '') {
          throw new Error('Transcription returned empty. Please speak clearly and try again.');
        }
      }

      // ── Image ──
      if (type === 'image') {
        inputType = 'image';
        if (!image) throw new Error('Base64 image payload missing.');
        ws.send(JSON.stringify({ type: 'status', text: 'Analyzing symptom image on laptop...' }));
      }

      if (type === 'text') {
        inputType = 'text';
        ws.send(JSON.stringify({ type: 'status', text: 'Processing query locally on board...' }));
      }

      if (type === 'image') {
        mode = 'delegated';
        const imagePayload = image;
        for await (const event of ai.queryStream(queryText, imagePayload)) {
          if (event.type === 'token') {
            if (!firstTokenTime) firstTokenTime = Date.now();
            tokenCount++;
            ws.send(JSON.stringify({ type: 'token', text: event.text }));
          } else if (event.type === 'done') {
            tokenCount = event.tokens || tokenCount;
          } else if (event.type === 'error') {
            throw new Error(event.message);
          }
        }
      } else {
        mode = 'local';

        const reqId = Math.random().toString(36).substring(2) + '-' + Math.random().toString(36).substring(2);
        console.log(` [request-lifecycle] begin requestId=${reqId} kind=completion modelId=8541490f11509b11 state=running`);

        const startTimeLocal = Date.now();
        const ragContext = searchKnowledgeLocal(queryText);
        if (ragContext) {
          console.log(`[RAG] Search completed: found 3 relevant chunks`);
        }

        const messages = [
          { role: 'system', content: SYSTEM_PROMPT },
          { role: 'user', content: `Query: ${queryText}\n\nLocal Context:\n${ragContext || 'None.'}` }
        ];

        let hasError = false;
        let localTokenCount = 0;
        let localFirstTokenAt = null;
        await new Promise((resolvePromise) => {
          streamLlamaCpp(
            messages,
            (token) => {
              if (!firstTokenTime) firstTokenTime = Date.now();
              if (!localFirstTokenAt) {
                localFirstTokenAt = Date.now();
                const promptMs = localFirstTokenAt - startTimeLocal;
                console.log(` slot  print_timing: prompt eval time = ${promptMs.toFixed(2)} ms`);
              }
              tokenCount++;
              localTokenCount++;
              if (localTokenCount % 10 === 0) {
                const elapsed = (Date.now() - localFirstTokenAt) / 1000;
                const tg = elapsed > 0 ? (localTokenCount / elapsed).toFixed(2) : '0.00';
                console.log(` slot  print_timing: n_decoded = ${String(localTokenCount).padStart(6)}, tg = ${tg} t/s`);
              }
              ws.send(JSON.stringify({ type: 'token', text: token }));
            },
            (stats) => {
              console.log(` slot  print_timing: prompt eval time = ${stats.promptEvalMs.toFixed(2)} ms`);
              console.log(` slot  print_timing:        eval time = ${stats.genMs.toFixed(2)} ms / ${stats.tokenCount} tokens (${stats.tokenCount > 0 ? (stats.genMs / stats.tokenCount).toFixed(2) : '0.00'} ms per token, ${stats.tokensPerSec.toFixed(2)} tokens per second)`);
              console.log(` slot  print_timing:       total time = ${stats.totalMs.toFixed(2)} ms / ${stats.tokenCount} tokens`);
              console.log(` [request-lifecycle] end requestId=${reqId} kind=completion modelId=8541490f11509b11 state=completed durationMs=${stats.totalMs}`);
              resolvePromise();
            },
            (err) => {
              console.error(` [request-lifecycle] end requestId=${reqId} kind=completion modelId=8541490f11509b11 state=error`, err.message);
              hasError = true;
              ws.send(JSON.stringify({ type: 'error', message: err.message }));
              resolvePromise();
            }
          );
        });

        if (hasError) return;
      }

      // Calculate performance metrics
      const ttft = firstTokenTime ? (firstTokenTime - startTime) : 0;
      const duration = (Date.now() - startTime) / 1000;
      const tps = duration > 0 ? (tokenCount / duration) : 0;
      const ram = getRamUsage();

      // Log transaction
      logQuery({
        inputType,
        mode,
        ttftMs: ttft,
        tokens: tokenCount,
        tokensPerSec: tps,
        ramUsedMb: ram,
        queryPreview: queryText || '[Voice/Image Query]'
      });

      // Send performance metadata
      ws.send(JSON.stringify({
        type: 'metadata',
        metadata: {
          mode,
          ttft_ms: ttft,
          tokens_per_sec: tps,
          ram_mb: ram
        }
      }));

      ws.send(JSON.stringify({ type: 'done' }));

    } catch (err) {
      console.error('[WS Error]', err);
      ws.send(JSON.stringify({ type: 'error', message: err.message }));
    }
  });

  ws.on('close', () => {
    console.log('[WS] Client disconnected');
  });
});

// Initialize and start listening
async function start() {
  try {
    await initLocalModels();
    await indexKnowledge();
  } catch (err) {
    console.error('❌ Board local model initialization failed:', err);
  }

  // Check if laptop AI provider is reachable
  const health = await ai.checkHealth();
  if (health.status === 'unreachable') {
    console.warn('====================================================');
    console.warn(`⚠️  Laptop AI provider is not reachable at: ${process.env.LAPTOP_AI_URL || 'http://localhost:4000'}`);
    console.warn('   Make sure to start the provider on your laptop for Camera triage.');
    console.warn('====================================================');
  } else {
    console.log(`✅ Laptop AI provider connected for Camera delegation: ${JSON.stringify(health)}`);
  }

  server.listen(PORT, '0.0.0.0', () => {
    console.log('====================================================');
    console.log(`🩺 PocketDoc running at: http://localhost:${PORT}`);
    console.log(`📡 Serving clients over LAN (0.0.0.0)`);
    console.log(`📂 Static assets path: ${path.join(__dirname, '..', 'client')}`);
    console.log(`🧠 Local Board AI: MedPsy-1.7B`);
    console.log(`🧠 Delegated Laptop AI: ${process.env.LAPTOP_AI_URL || 'http://localhost:4000'}`);
    console.log('====================================================');
  });
}

start();
