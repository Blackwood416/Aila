#!/usr/bin/env node
'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const repoRoot = path.resolve(__dirname, '..', '..');
const appPath = path.join(repoRoot, 'src', 'server', 'webui', 'app.js');
const appSource = fs.readFileSync(appPath, 'utf8');

function extractFunctionSource(source, fnName) {
  const asyncMarker = `async function ${fnName}(`;
  const syncMarker = `function ${fnName}(`;
  let start = source.indexOf(asyncMarker);
  if (start === -1) start = source.indexOf(syncMarker);
  assert.notEqual(start, -1, `Could not find ${fnName} in app.js`);
  const parenStart = source.indexOf('(', start);
  assert.notEqual(parenStart, -1, `Could not find opening paren for ${fnName}`);
  let pDepth = 0;
  let parenEnd = -1;
  for (let i = parenStart; i < source.length; i++) {
    if (source[i] === '(') pDepth++;
    else if (source[i] === ')') {
      pDepth--;
      if (pDepth === 0) { parenEnd = i; break; }
    }
  }
  assert.notEqual(parenEnd, -1, `Could not find closing paren for ${fnName}`);
  const braceStart = source.indexOf('{', parenEnd);
  assert.notEqual(braceStart, -1, `Could not find opening brace for ${fnName}`);
  let depth = 0;
  let inSingle = false;
  let inDouble = false;
  let inTemplate = false;
  let inLineComment = false;
  let inBlockComment = false;
  let escaped = false;
  for (let i = braceStart; i < source.length; i++) {
    const ch = source[i];
    const next = source[i + 1];
    if (inLineComment) {
      if (ch === '\n') inLineComment = false;
      continue;
    }
    if (inBlockComment) {
      if (ch === '*' && next === '/') {
        inBlockComment = false;
        i++;
      }
      continue;
    }
    if (escaped) {
      escaped = false;
      continue;
    }
    if (inSingle) {
      if (ch === '\\') escaped = true;
      else if (ch === "'") inSingle = false;
      continue;
    }
    if (inDouble) {
      if (ch === '\\') escaped = true;
      else if (ch === '"') inDouble = false;
      continue;
    }
    if (inTemplate) {
      if (ch === '\\') escaped = true;
      else if (ch === '`') inTemplate = false;
      continue;
    }
    if (ch === '/' && next === '/') {
      inLineComment = true;
      i++;
      continue;
    }
    if (ch === '/' && next === '*') {
      inBlockComment = true;
      i++;
      continue;
    }
    if (ch === "'") { inSingle = true; continue; }
    if (ch === '"') { inDouble = true; continue; }
    if (ch === '`') { inTemplate = true; continue; }
    if (ch === '{') depth++;
    else if (ch === '}') {
      depth--;
      if (depth === 0) return source.slice(start, i + 1);
    }
  }
  throw new Error(`Unclosed function body for ${fnName}`);
}

function makeByteReader(chunks) {
  let idx = 0;
  return {
    async read() {
      if (idx < chunks.length) {
        const value = chunks[idx++];
        return { value, done: false };
      }
      return { value: undefined, done: true };
    },
  };
}

function makeChunkResponse(chunks) {
  const byteChunks = chunks.map((c) => (typeof c === 'string' ? Buffer.from(c, 'utf8') : c));
  return {
    ok: true,
    status: 200,
    body: {
      getReader() {
        return makeByteReader(byteChunks);
      },
    },
  };
}

function createHarness(apiFetchImpl, options = {}) {
  let idSeq = 0;
  let nowPerf = 1000;
  let liveScheduleCount = 0;
  let saveCount = 0;
  let finalRenderCount = 0;
  const intervals = new Set();
  const timeouts = new Set();
  const decoderCalls = [];

  class TrackingTextDecoder extends TextDecoder {
    constructor(label, opts) {
      super(label, opts);
    }
    decode(input, opts) {
      decoderCalls.push({
        hasInput: input !== undefined,
        stream: Boolean(opts && opts.stream),
      });
      return super.decode(input, opts);
    }
  }

  const state = {
    server: { modelId: 'test-model' },
    activeStreams: new Map(),
    viewMode: 'single',
    activeId: 'sess-1',
  };

  const windowObj = options.window || {};
  const sandbox = {
    state,
    window: windowObj,
    JSON,
    AbortController,
    TextDecoder: options.TextDecoder || TrackingTextDecoder,
    performance: {
      now() {
        nowPerf += 10;
        return nowPerf;
      },
    },
    setInterval(fn, ms) {
      const handle = { fn, ms };
      intervals.add(handle);
      return handle;
    },
    clearInterval(handle) {
      intervals.delete(handle);
    },
    setTimeout(fn, ms) {
      const handle = { fn, ms };
      timeouts.add(handle);
      return handle;
    },
    clearTimeout(handle) {
      timeouts.delete(handle);
    },
    uid: () => `msg-${++idSeq}`,
    isSessionStreaming: (sid) => state.activeStreams.has(sid),
    apiFetch: apiFetchImpl,
    buildPayload: (history) => ({ messages: history, stream: true }),
    renderSessions: () => {},
    renderSingleMessages: (isFinal) => { if (isFinal) finalRenderCount++; },
    renderConcurrentPaneBySession: () => {},
    renderComposerState: () => {},
    updateModelUi: () => {},
    scheduleHealthPoll: () => {},
    shouldPollHealth: () => false,
    refreshHealth: () => {},
    updateThinkingLabels: () => {},
    scheduleLiveAssistantDom: () => { liveScheduleCount++; },
    saveSessions: () => { saveCount++; },
  };

  const names = [
    'splitInlineThink',
    'createThinkState',
    'advanceThinkState',
    'streamAssistantResponse',
  ];
  const bundle = "'use strict';\n" +
    names.map((n) => extractFunctionSource(appSource, n)).join('\n\n') +
    `\n({ ${names.join(', ')} });`;

  const exportsObj = vm.runInNewContext(bundle, sandbox, { filename: appPath });
  return {
    streamAssistantResponse: exportsObj.streamAssistantResponse,
    state,
    decoderCalls,
    getStats: () => ({
      liveScheduleCount,
      saveCount,
      finalRenderCount,
      activeIntervals: intervals.size,
      activeStreams: state.activeStreams.size,
    }),
  };
}

function makeSession() {
  return {
    id: 'sess-1',
    title: 'Test',
    updatedAt: 0,
    messages: [{ id: 'u-1', role: 'user', content: 'hello' }],
  };
}

async function testUnterminatedContentAtEof() {
  const h = createHarness(async () => makeChunkResponse([
    'data: {"choices":[{"delta":{"content":"Hello "}}]}\n\n',
    'data: {"choices":[{"delta":{"content":"FINAL_TOKEN"}}]}',
  ]));
  const session = makeSession();
  await h.streamAssistantResponse(session);

  assert.equal(session.messages.length, 2);
  const msg = session.messages[1];
  assert.equal(msg.content, 'Hello FINAL_TOKEN');
  assert.equal(msg.error, null);
  assert.equal(msg.stopped, false);
  assert.equal(h.getStats().activeIntervals, 0);
  assert.equal(h.getStats().activeStreams, 0);
  assert.equal(h.getStats().finalRenderCount, 1);
  assert.ok(h.decoderCalls.some((c) => !c.stream), 'Expected TextDecoder.decode() EOF flush without stream:true');
}

async function testSingleUnterminatedFrameSetsFirstTokenTimingAndInlineThink() {
  const h = createHarness(async () => makeChunkResponse([
    'data: {"choices":[{"delta":{"content":"<think>plan</think>Answer"}}]}',
  ]));
  const session = makeSession();
  await h.streamAssistantResponse(session);

  const msg = session.messages[1];
  assert.equal(msg.content, '<think>plan</think>Answer');
  assert.equal(msg.thinkingActive, false);
  assert.equal(msg.thinkExpanded, false);
  assert.ok(msg.decodeMs >= 1);
  assert.ok(msg.genMs >= msg.decodeMs);
  assert.equal(h.getStats().liveScheduleCount, 1);
}

async function testUnterminatedReasoningAtEof() {
  const h = createHarness(async () => makeChunkResponse([
    'data: {"choices":[{"delta":{"reasoning_content":"step 1; "}}]}\n\n',
    'data: {"choices":[{"delta":{"reasoning_content":"step 2 final"}}]}',
  ]));
  const session = makeSession();
  await h.streamAssistantResponse(session);

  const msg = session.messages[1];
  assert.equal(msg.reasoning, 'step 1; step 2 final');
  assert.equal(msg.thinkingActive, false);
  assert.equal(msg.error, null);
}

async function testUnterminatedUsageAtEof() {
  const usage = { prompt_tokens: 12, completion_tokens: 34, total_tokens: 46 };
  const h = createHarness(async () => makeChunkResponse([
    'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n',
    `data: ${JSON.stringify({ usage })}`,
  ]));
  const session = makeSession();
  await h.streamAssistantResponse(session);

  const msg = session.messages[1];
  assert.equal(msg.content, 'ok');
  assert.deepEqual(msg.usage, usage);
  assert.equal(msg.error, null);
}

async function testUnterminatedErrorFrameAtEof() {
  let capturedErr = null;
  const h = createHarness(
    async () => makeChunkResponse([
      'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n',
      'data: {"error":{"code":"cuda_oom","message":"CUDA out of memory"}}',
    ]),
    {
      window: {
        AilaExtras: {
          errorToInfo(err, ctx) {
            capturedErr = { err, ctx };
            return { code: err.apiCode, summary: err.rawMessage };
          },
          formatFriendlyError(info) {
            return { summary: `${info.code}: ${info.summary}` };
          },
        },
      },
    }
  );
  const session = makeSession();
  await h.streamAssistantResponse(session);

  const msg = session.messages[1];
  assert.equal(msg.content, 'partial');
  assert.ok(capturedErr, 'Expected chunk.error at EOF to be caught');
  assert.equal(capturedErr.ctx, 'chat');
  assert.equal(capturedErr.err.apiCode, 'cuda_oom');
  assert.equal(capturedErr.err.rawMessage, 'CUDA out of memory');
  assert.equal(capturedErr.err.errorContext, 'chat');
  assert.equal(msg.error, 'cuda_oom: CUDA out of memory');
  assert.deepEqual(msg.errorInfo, { code: 'cuda_oom', summary: 'CUDA out of memory' });
}

async function testMultiByteUtf8SplitAcrossChunksAndEofFlush() {
  // Split a 3-byte CJK character ("好": E5 A5 BD) and 4-byte emoji ("🚀": F0 9F 9A 80) across chunks
  // with NO trailing newline at EOF.
  const fullFrame = 'data: {"choices":[{"delta":{"content":"你好🚀"}}]}';
  const rawBytes = Buffer.from(fullFrame, 'utf8');
  const splitA = rawBytes.indexOf(0xE5) + 2; // mid-character inside "好"
  const splitB = rawBytes.indexOf(0xF0) + 2; // mid-character inside "🚀"
  const chunks = [
    rawBytes.subarray(0, splitA),
    rawBytes.subarray(splitA, splitB),
    rawBytes.subarray(splitB),
  ];

  const h = createHarness(async () => makeChunkResponse(chunks));
  const session = makeSession();
  await h.streamAssistantResponse(session);

  const msg = session.messages[1];
  assert.equal(msg.content, '你好🚀');
  assert.equal(msg.error, null);

  // Also verify a custom TextDecoder that only emits buffered bytes on the final stream:false flush.
  class DeferredFlushDecoder {
    constructor() {
      this.pending = [];
      this.flushed = false;
    }
    decode(input, opts) {
      if (opts && opts.stream) {
        this.pending.push(Buffer.from(input));
        return '';
      }
      this.flushed = true;
      return Buffer.concat(this.pending).toString('utf8');
    }
  }
  const h2 = createHarness(
    async () => makeChunkResponse(['data: {"choices":[{"delta":{"content":"FLUSHED_BY_DECODER"}}]}']),
    { TextDecoder: DeferredFlushDecoder }
  );
  const session2 = makeSession();
  await h2.streamAssistantResponse(session2);
  assert.equal(session2.messages[1].content, 'FLUSHED_BY_DECODER');
}

async function testDoneTerminationAtEofStopsSubsequentLines() {
  // Use a custom decoder that returns two lines on EOF flush: [DONE] followed by an error frame.
  class MultiLineEofDecoder {
    decode(input, opts) {
      if (opts && opts.stream) return '';
      return 'data: [DONE]\ndata: {"error":{"code":"should_not_run","message":"ignored"}}';
    }
  }
  const h = createHarness(
    async () => makeChunkResponse(['x']),
    { TextDecoder: MultiLineEofDecoder }
  );
  const session = makeSession();
  await h.streamAssistantResponse(session);

  const msg = session.messages[1];
  assert.equal(msg.error, null, 'Lines after data: [DONE] at EOF must not be processed');

  // Also verify single trailing `data: [DONE]` without newline completes cleanly.
  const h2 = createHarness(async () => makeChunkResponse([
    'data: {"choices":[{"delta":{"content":"done-ok"}}]}\n\n',
    'data: [DONE]',
  ]));
  const session2 = makeSession();
  await h2.streamAssistantResponse(session2);
  assert.equal(session2.messages[1].content, 'done-ok');
  assert.equal(session2.messages[1].error, null);
}

async function testMalformedJsonAtEofIsIgnored() {
  const h = createHarness(async () => makeChunkResponse([
    'data: {"choices":[{"delta":{"content":"kept"}}]}\n\n',
    'data: {"choices":[{"delta":{"content":"truncated',
  ]));
  const session = makeSession();
  await h.streamAssistantResponse(session);

  const msg = session.messages[1];
  assert.equal(msg.content, 'kept');
  assert.equal(msg.error, null);
}

async function testNormalNewlineTerminatedAndAbortUnchanged() {
  // Normal newline-terminated stream with early [DONE] before unread trailing chunk.
  let readCount = 0;
  const h = createHarness(async () => ({
    ok: true,
    status: 200,
    body: {
      getReader() {
        const frames = [
          Buffer.from('data: {"choices":[{"delta":{"content":"normal"}}]}\ndata: [DONE]\n', 'utf8'),
          Buffer.from('data: {"choices":[{"delta":{"content":"SHOULD_NOT_READ"}}]}\n', 'utf8'),
        ];
        return {
          async read() {
            if (readCount < frames.length) {
              return { value: frames[readCount++], done: false };
            }
            return { value: undefined, done: true };
          },
        };
      },
    },
  }));
  const session = makeSession();
  await h.streamAssistantResponse(session);
  assert.equal(session.messages[1].content, 'normal');
  assert.equal(readCount, 1, 'Stream should stop reading immediately after [DONE]');

  // AbortError handling remains intact.
  const hAbort = createHarness(async () => ({
    ok: true,
    status: 200,
    body: {
      getReader() {
        return {
          async read() {
            const err = new Error('aborted');
            err.name = 'AbortError';
            throw err;
          },
        };
      },
    },
  }));
  const sessionAbort = makeSession();
  await hAbort.streamAssistantResponse(sessionAbort);
  assert.equal(sessionAbort.messages[1].stopped, true);
  assert.equal(sessionAbort.messages[1].error, null);
}

async function main() {
  await testUnterminatedContentAtEof();
  await testSingleUnterminatedFrameSetsFirstTokenTimingAndInlineThink();
  await testUnterminatedReasoningAtEof();
  await testUnterminatedUsageAtEof();
  await testUnterminatedErrorFrameAtEof();
  await testMultiByteUtf8SplitAcrossChunksAndEofFlush();
  await testDoneTerminationAtEofStopsSubsequentLines();
  await testMalformedJsonAtEofIsIgnored();
  await testNormalNewlineTerminatedAndAbortUnchanged();
  console.log('All webui SSE stream EOF flush tests passed.');
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
