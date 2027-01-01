#!/usr/bin/env node
'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const { performance } = require('node:perf_hooks');

const repoRoot = path.resolve(__dirname, '..', '..');
const markdownPath = path.join(repoRoot, 'src', 'server', 'webui', 'markdown.js');
const appPath = path.join(repoRoot, 'src', 'server', 'webui', 'app.js');

function loadMarkdownApi(windowOverrides = {}) {
  const code = fs.readFileSync(markdownPath, 'utf8');
  const sandbox = { window: { ...windowOverrides } };
  vm.runInNewContext(code, sandbox, { filename: markdownPath });
  assert.ok(sandbox.window.AilaMarkdown, 'AilaMarkdown must be attached to window');
  return sandbox.window.AilaMarkdown;
}

function extractFunctionSource(source, fnName) {
  const marker = `function ${fnName}(`;
  const start = source.indexOf(marker);
  assert.notEqual(start, -1, `Could not find ${marker} in app.js`);
  const braceStart = source.indexOf('{', start);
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

function loadAppHelpers() {
  const code = fs.readFileSync(appPath, 'utf8');
  const names = [
    'splitInlineThink',
    'createThinkState',
    'advanceThinkState',
    'getMessageParts',
    'normalizeLiveContent',
  ];
  const bundle = "'use strict';\n" +
    names.map((n) => extractFunctionSource(code, n)).join('\n\n') +
    `\nreturn { ${names.join(', ')} };`;
  return new Function(bundle)();
}

const mdApi = loadMarkdownApi();
const app = loadAppHelpers();

function runThinkStateEquivalenceTests() {
  const samples = [
    'Plain response without think tags.',
    '<think>Quick thought</think>\n\nFinal answer here.',
    '<think>Multi\nline\nthought</think>\n\n\nAnswer after blank lines.',
    'Prefix text <think>inner reasoning</think>\n\nSuffix text.',
    '\n\n<think>Leading newlines before think</think>\n\nAnswer.',
    'Stray </think> before <think>real thought</think>\nActual answer.',
    '<think>First</think> mid <think>Second</think> end',
    '<think></think>Immediate close',
    '<think>Unclosed thinking block that streams until end',
    'No open tag </think> just close tag',
  ];

  const chunkPlans = [
    (s) => [...s], // 1-char chunks (splits every tag at every byte)
    (s) => {
      const out = [];
      for (let i = 0; i < s.length; i += 3) out.push(s.slice(i, i + 3));
      return out;
    },
    (s) => [s], // single chunk (both <think> and </think> in one chunk)
  ];

  for (const sample of samples) {
    for (const makeChunks of chunkPlans) {
      const chunks = makeChunks(sample);
      const msg = { content: '', reasoning: '', thinkingActive: false, _thinkState: app.createThinkState() };
      for (const chunk of chunks) {
        const prevLen = msg.content.length;
        msg.content += chunk;
        app.advanceThinkState(msg, prevLen);

        const liveParts = app.getMessageParts(msg, true);
        const refMsg = { content: msg.content, reasoning: '', thinkingActive: false };
        const refParts = app.getMessageParts(refMsg, true);
        assert.deepEqual(liveParts, refParts, `Mismatch for sample=${JSON.stringify(sample)} at prefix=${JSON.stringify(msg.content)}`);

        const nonLiveParts = app.getMessageParts(msg, false);
        const refNonLive = app.getMessageParts(refMsg, false);
        assert.deepEqual(nonLiveParts, refNonLive, `Non-live mismatch for sample=${JSON.stringify(sample)}`);
      }
    }
  }

  // Explicit split-tag boundary tests
  {
    const msg = { content: '', reasoning: '', thinkingActive: false, _thinkState: app.createThinkState() };
    const chunks = ['Hello <thi', 'nk>step 1', ' step 2</thi', 'nk>\n\nDone!'];
    const phases = [];
    for (const c of chunks) {
      const prevLen = msg.content.length;
      msg.content += c;
      phases.push(app.advanceThinkState(msg, prevLen).phase);
      const ref = app.splitInlineThink(msg.content);
      const live = app.getMessageParts(msg, true);
      assert.equal(live.reasoning, ref.reasoning);
      assert.equal(live.content, ref.answer);
      assert.equal(live.thinkingActive, ref.thinkingOpen);
    }
    assert.deepEqual(phases, ['none', 'open', 'open', 'closed']);
  }

  // Both <think> and </think> in a single chunk
  {
    const msg = { content: '', reasoning: '', thinkingActive: false, _thinkState: app.createThinkState() };
    const res = (() => {
      const prevLen = msg.content.length;
      msg.content += '<think>instant</think>\nResult';
      return app.advanceThinkState(msg, prevLen);
    })();
    assert.equal(res.phase, 'closed');
    assert.equal(res.openedAndClosedInChunk, true);
    assert.deepEqual(app.getMessageParts(msg, true), {
      reasoning: 'instant',
      content: 'Result',
      thinkingActive: false,
    });
  }

  // msg.reasoning already populated takes precedence over inline <think>
  {
    const msg = {
      content: '<think>ignored</think>hello',
      reasoning: 'server reasoning',
      thinkingActive: false,
      _thinkState: app.createThinkState(),
    };
    assert.deepEqual(app.getMessageParts(msg, true), {
      reasoning: 'server reasoning',
      content: '<think>ignored</think>hello',
      thinkingActive: false,
    });
  }
}

function runBoundaryScannerEquivalenceTests() {
  // Backward compatibility: single-argument calls
  assert.equal(mdApi.splitStableBoundary(''), 0);
  assert.equal(mdApi.splitStableBoundary('hello'), 0);
  assert.equal(mdApi.splitStableBoundary('hello\n\nworld'), 7);

  const docs = [
    'First paragraph.\n\nSecond paragraph.\n\nThird line without trailing newline',
    'Intro\n\n```js\nconst a = 1;\n\nconst b = 2;\n```\n\nAfter code.\n',
    'Intro\n\n````markdown\n```\nnested fence\n```\n````\n\nDone\n',
    'Tilde block:\n\n~~~py\ndef f():\n    return 1\n~~~\nNext line\n\nEnd\n',
    // Info string containing backtick is NOT a fence open; splitting mid-line tests partial-line re-parse
    'Paragraph\n\n```js`notafence\nstill text\n\nnext para\n',
    // Open fence never closed
    'Header\n\n```cpp\nint main() {\n\n  return 0;\n}',
    // Blank lines with spaces and tabs
    'Line 1\n   \t  \nLine 2\n\nLine 3\n',
    // Multiline and single-line LaTeX math blocks ($$ and \[)
    'Intro\n\n$$\nE = mc^2\n\nF = ma\n$$\n\nAfter math.\n',
    'Single line math:\n$$a^2 + b^2 = c^2$$\nNext paragraph.\n',
    'Bracket math:\n\\[\n\\int_0^1 x^2 dx = \\frac{1}{3}\n\\]\nDone.\n',
    'Single bracket:\n\\[x + y = z\\]\nTail',
    // Open math block never closed
    'Header\n\n$$\n\\sum_{i=1}^n i\n\nstill open',
  ];

  for (const doc of docs) {
    // 1-char streaming steps
    const state1 = { scanPos: 0, fence: null, mathFence: null, hasContent: false, lastSafe: 0 };
    for (let i = 1; i <= doc.length; i++) {
      const prefix = doc.slice(0, i);
      const inc = mdApi.splitStableBoundary(prefix, state1);
      const full = mdApi.splitStableBoundary(prefix);
      assert.equal(inc, full, `1-char mismatch at i=${i} for doc=${JSON.stringify(doc.slice(0, 40))}`);
      // Persisted scanPos must never advance past the last '\n'
      const lastNl = prefix.lastIndexOf('\n');
      assert.equal(state1.scanPos, lastNl === -1 ? 0 : lastNl + 1);
    }

    // Variable chunk steps
    const state2 = { scanPos: 0, fence: null, mathFence: null, hasContent: false, lastSafe: 0 };
    for (let i = 7; i <= doc.length + 7; i += 7) {
      const prefix = doc.slice(0, Math.min(i, doc.length));
      const inc = mdApi.splitStableBoundary(prefix, state2);
      const full = mdApi.splitStableBoundary(prefix);
      assert.equal(inc, full, `7-char mismatch at i=${i}`);
    }
  }

  // Defensive reset if state.scanPos > text.length
  {
    const state = { scanPos: 500, fence: { ch: '`', len: 3, lang: 'js' }, mathFence: '$$', hasContent: true, lastSafe: 400 };
    const res = mdApi.splitStableBoundary('Short\n\nText', state);
    assert.equal(res, 7);
    assert.equal(state.scanPos, 7);
    assert.equal(state.fence, null);
    assert.equal(state.mathFence, null);
  }
}

function runLiveNormalizationAndReuseTests() {
  const simulateLiveSync = (contentEl, msgId, lang, content) => {
    const prevRawLen = contentEl._liveRawLen || 0;
    const rawHeadSample = content.slice(0, Math.min(64, prevRawLen));
    const rawTailSample = content.slice(Math.max(0, prevRawLen - 16), prevRawLen);
    const canReuse = Boolean(
      contentEl._liveMdBody &&
      contentEl._liveLang === lang &&
      contentEl._liveMsgId === msgId &&
      content.length >= prevRawLen &&
      rawHeadSample === (contentEl._liveRawHead || '') &&
      rawTailSample === (contentEl._liveRawTail || '')
    );
    if (!canReuse) {
      contentEl._liveMdBody = true;
      contentEl._liveCommittedLen = 0;
      contentEl._liveBoundaryState = { scanPos: 0, fence: null, hasContent: false, lastSafe: 0 };
      contentEl._liveLang = lang;
      contentEl._liveMsgId = msgId;
    }
    const norm = app.normalizeLiveContent(contentEl, content, canReuse);
    const splitPos = mdApi.splitStableBoundary(norm, contentEl._liveBoundaryState);
    if (splitPos > contentEl._liveCommittedLen) {
      contentEl._liveCommittedLen = splitPos;
    }
    return { canReuse, norm, splitPos };
  };

  // CRLF split across frames, standalone CR, and no-op frames in between
  {
    const el = {};
    const frames = [
      'Line 1\r',
      'Line 1\r',           // no-op frame while ending with CR
      'Line 1\r\n',         // LF completes CRLF -> still single \n
      'Line 1\r\n\r',       // second line starts with CR
      'Line 1\r\n\r\nLine 2', // blank line committed
      'Line 1\r\n\r\nLine 2\r',
      'Line 1\r\n\r\nLine 2\r\r',
      'Line 1\r\n\r\nLine 2\r\r\nLine 3\n\nTail',
    ];
    for (let i = 0; i < frames.length; i++) {
      const raw = frames[i];
      const { canReuse, norm, splitPos } = simulateLiveSync(el, 'msg-1', 'en', raw);
      assert.equal(canReuse, i > 0, `Expected canReuse=${i > 0} on frame ${i}`);
      const expectedNorm = raw.replace(/\r\n?/g, '\n');
      assert.equal(norm, expectedNorm, `Norm mismatch on frame ${i}`);
      assert.equal(splitPos, mdApi.splitStableBoundary(expectedNorm), `Boundary mismatch on frame ${i}`);
    }
  }

  // Pure LF stream keeps _liveHasCr = false
  {
    const el = {};
    const frames = ['Hello', 'Hello world\n\n', 'Hello world\n\n```js\nconst x = 1;\n```\n'];
    for (let i = 0; i < frames.length; i++) {
      const { norm, splitPos } = simulateLiveSync(el, 'msg-2', 'en', frames[i]);
      assert.equal(el._liveHasCr, false);
      assert.equal(norm, frames[i]);
      assert.equal(splitPos, mdApi.splitStableBoundary(frames[i]));
    }
  }

  // Prefix mutation fails canReuse and resets boundary + normalization state
  {
    const el = {};
    simulateLiveSync(el, 'msg-3', 'en', 'Para 1\n\n```js\nopen code\n');
    assert.ok(el._liveBoundaryState.fence !== null);
    const r = simulateLiveSync(el, 'msg-3', 'en', 'Replaced prefix\n\nClean paragraph\n\nTail');
    assert.equal(r.canReuse, false);
    assert.equal(el._liveBoundaryState.fence, null);
    assert.equal(r.splitPos, mdApi.splitStableBoundary('Replaced prefix\n\nClean paragraph\n\nTail'));
  }

  // Mid-string mutation (>64 chars) fails canReuse via _liveRawTail check
  {
    const el = {};
    const p1 = 'A'.repeat(80) + 'ORIGINAL_TAIL_123';
    simulateLiveSync(el, 'msg-4', 'en', p1);
    const p2 = 'A'.repeat(80) + 'MUTATED__TAIL_999_extra';
    const r = simulateLiveSync(el, 'msg-4', 'en', p2);
    assert.equal(r.canReuse, false);
  }
}

function build50KStreamingResponse() {
  const thinkBody = 'Analyzing step by step. '.repeat(250); // ~6 KB thinking
  const parts = [`<think>${thinkBody}</think>\n\n`];
  let idx = 0;
  while (parts.join('').length < 51200) {
    parts.push(
      `## Section ${idx}\n\n` +
      `This is paragraph ${idx} with **bold**, \`inline_code\`, and [a link](https://example.com/${idx}).\n\n` +
      '```js\n' +
      `function compute_${idx}(x) {\n` +
      `  return x * ${idx + 1} + ${idx};\n` +
      '}\n' +
      '```\n\n'
    );
    idx++;
  }
  return parts.join('').slice(0, 51200);
}

function splitIntoChunks(text, numChunks) {
  const chunks = [];
  const base = Math.floor(text.length / numChunks);
  const rem = text.length % numChunks;
  let offset = 0;
  for (let i = 0; i < numChunks; i++) {
    const size = base + (i < rem ? 1 : 0);
    chunks.push(text.slice(offset, offset + size));
    offset += size;
  }
  return chunks;
}

function runMicroBenchmark() {
  const fullText = build50KStreamingResponse();
  const chunks = splitIntoChunks(fullText, 2000);
  const totalChunks = chunks.length;
  const targetFrames = 300;
  const frameSet = new Set();
  for (let f = 0; f < targetFrames; f++) {
    frameSet.add(Math.floor(((f + 1) * totalChunks) / targetFrames) - 1);
  }

  const runBaseline = () => {
    const msg = { content: '', reasoning: '', thinkingActive: false };
    let lastSplit = 0;
    let frameCount = 0;
    for (let i = 0; i < totalChunks; i++) {
      const delta = chunks[i];
      if (!msg.reasoning && (msg.content + delta).includes('<think>')) {
        msg.thinkingActive = true;
      } else {
        msg.thinkingActive = false;
      }
      msg.content += delta;
      if (!msg.reasoning && msg.content.includes('</think>')) {
        msg.thinkingActive = false;
      }
      if (frameSet.has(i)) {
        frameCount++;
        const parts = app.getMessageParts(msg, true);
        if (parts.content) {
          const norm = parts.content.includes('\r') ? parts.content.replace(/\r\n?/g, '\n') : parts.content;
          lastSplit = mdApi.splitStableBoundary(norm);
        }
      }
    }
    return { lastSplit, frameCount };
  };

  const runIncremental = () => {
    const msg = { content: '', reasoning: '', thinkingActive: false, _thinkState: app.createThinkState() };
    const contentEl = {};
    let lastSplit = 0;
    let frameCount = 0;
    for (let i = 0; i < totalChunks; i++) {
      const delta = chunks[i];
      const prevLen = msg.content.length;
      msg.content += delta;
      if (!msg.reasoning) {
        const { phase } = app.advanceThinkState(msg, prevLen);
        msg.thinkingActive = phase === 'open';
      } else {
        msg.thinkingActive = false;
      }
      if (frameSet.has(i)) {
        frameCount++;
        const parts = app.getMessageParts(msg, true);
        if (parts.content) {
          const prevRawLen = contentEl._liveRawLen || 0;
          const rawHeadSample = parts.content.slice(0, Math.min(64, prevRawLen));
          const rawTailSample = parts.content.slice(Math.max(0, prevRawLen - 16), prevRawLen);
          const canReuse = Boolean(
            contentEl._liveMdBody &&
            parts.content.length >= prevRawLen &&
            rawHeadSample === (contentEl._liveRawHead || '') &&
            rawTailSample === (contentEl._liveRawTail || '')
          );
          if (!canReuse) {
            contentEl._liveMdBody = true;
            contentEl._liveBoundaryState = { scanPos: 0, fence: null, hasContent: false, lastSafe: 0 };
          }
          const norm = app.normalizeLiveContent(contentEl, parts.content, canReuse);
          lastSplit = mdApi.splitStableBoundary(norm, contentEl._liveBoundaryState);
        }
      }
    }
    return { lastSplit, frameCount };
  };

  // Warmup
  const warmBase = runBaseline();
  const warmInc = runIncremental();
  assert.equal(warmInc.lastSplit, warmBase.lastSplit, 'Benchmark final splitPos must match baseline');
  assert.equal(warmInc.frameCount, warmBase.frameCount);

  const iterations = 10;
  const t0 = performance.now();
  for (let r = 0; r < iterations; r++) runBaseline();
  const baselineMs = (performance.now() - t0) / iterations;

  const t1 = performance.now();
  for (let r = 0; r < iterations; r++) runIncremental();
  const incrementalMs = (performance.now() - t1) / iterations;

  const speedup = baselineMs / Math.max(incrementalMs, 0.001);
  console.log(
    `[benchmark] size=${fullText.length}B chunks=${totalChunks} frames=${warmInc.frameCount} ` +
    `baseline=${baselineMs.toFixed(2)}ms incremental=${incrementalMs.toFixed(2)}ms speedup=${speedup.toFixed(1)}x`
  );
  assert.ok(
    incrementalMs < baselineMs,
    `Expected incremental (${incrementalMs.toFixed(2)}ms) to be faster than baseline (${baselineMs.toFixed(2)}ms)`
  );
}

function runMathAccessibilityTests() {
  const expectedAttrs =
    'class="md-math-block" tabindex="0" role="region" aria-label="Display math formula" data-i18n-aria-label="mathBlockLabel"';

  // 1. Fallback rendering (without KaTeX or AilaI18n) via render() and renderBlocksHtml()
  {
    const rendered = mdApi.render('$$\nE = mc^2\n$$');
    assert.ok(rendered.includes(expectedAttrs), `Expected focusable region attrs in fallback render: ${rendered}`);
    assert.ok(rendered.includes('<code class="md-math-fallback">E = mc^2</code>'));

    const fastTail = mdApi.renderBlocksHtml('$$\n\\sum_{i=1}^n i', { fastTail: true });
    assert.ok(fastTail.includes(expectedAttrs), `Expected focusable region attrs in fastTail fallback: ${fastTail}`);
    assert.ok(fastTail.includes('<code class="md-math-fallback">\\sum_{i=1}^n i</code>'));

    // Inline math must not become a focusable math block region
    const inlineHtml = mdApi.render('Value $x + y$ here.');
    assert.ok(!inlineHtml.includes('md-math-block'), `Inline math should not emit md-math-block: ${inlineHtml}`);
    assert.ok(!inlineHtml.includes('tabindex="0"'), `Inline math should not emit tabindex: ${inlineHtml}`);
  }

  // 2. Mock KaTeX + localized AilaI18n: verify errorColor, output, and escaped localized aria-label
  {
    const calls = [];
    const customMd = loadMarkdownApi({
      AilaI18n: { t: (k) => (k === 'mathBlockLabel' ? '数学公式 <"test">' : k) },
      katex: {
        renderToString(src, opts) {
          calls.push({ src, opts });
          return '<span class="katex"><span class="katex-mathml"><math></math></span><span class="katex-html" aria-hidden="true">ok</span></span>';
        },
      },
    });
    const html = customMd.render('$$a^2 + b^2 = c^2$$');
    assert.equal(calls.length, 1);
    assert.equal(calls[0].opts.displayMode, true);
    assert.equal(calls[0].opts.throwOnError, false);
    assert.equal(calls[0].opts.output, 'htmlAndMathml');
    assert.equal(calls[0].opts.errorColor, 'var(--sem-error)');
    assert.ok(
      html.includes('class="md-math-block" tabindex="0" role="region" aria-label="数学公式 &lt;&quot;test&quot;&gt;" data-i18n-aria-label="mathBlockLabel"'),
      `Expected escaped localized aria-label: ${html}`
    );
    assert.ok(html.includes('class="katex-mathml"'));
  }

  // 3. Real vendored KaTeX: verify parse errors, unsupported commands, and MathML preservation
  {
    const katexPath = path.join(repoRoot, 'src', 'server', 'webui', 'vendor', 'katex', 'katex.min.js');
    const katex = require(katexPath);
    const katexMd = loadMarkdownApi({ katex });

    const validBlock = katexMd.render('$$\\int_0^1 x^2 \\, dx = \\frac{1}{3}$$');
    assert.ok(validBlock.includes(expectedAttrs), `Expected focusable region attrs on KaTeX display block: ${validBlock}`);
    assert.ok(validBlock.includes('class="katex-mathml"'), 'Expected .katex-mathml to be preserved');
    assert.ok(validBlock.includes('class="katex-html" aria-hidden="true"'), 'Expected .katex-html aria-hidden="true"');

    const parseErrorBlock = katexMd.render('$$\\frac{1}{$$');
    assert.ok(parseErrorBlock.includes(expectedAttrs));
    assert.ok(parseErrorBlock.includes('class="katex-error"'));
    assert.ok(parseErrorBlock.includes('color:var(--sem-error)'), `Expected var(--sem-error) on parse error: ${parseErrorBlock}`);
    assert.ok(!parseErrorBlock.includes('#cc0000'), `Hardcoded #cc0000 must not appear: ${parseErrorBlock}`);

    const unsupportedCmdBlock = katexMd.renderBlocksHtml('$$\\notarealcommand + x$$');
    assert.ok(unsupportedCmdBlock.includes(expectedAttrs));
    assert.ok(unsupportedCmdBlock.includes('color:var(--sem-error)'), `Expected var(--sem-error) on unsupported command: ${unsupportedCmdBlock}`);
    assert.ok(!unsupportedCmdBlock.includes('#cc0000'), `Hardcoded #cc0000 must not appear: ${unsupportedCmdBlock}`);

    const inlineError = katexMd.render('Bad inline $\\frac{1}{$ end.');
    assert.ok(inlineError.includes('class="md-math-inline"'));
    assert.ok(inlineError.includes('color:var(--sem-error)'));
    assert.ok(!inlineError.includes('#cc0000'));
    assert.ok(!inlineError.includes('tabindex="0"'));
  }
}

function runLazyKatexLoaderTests() {
  const code = fs.readFileSync(markdownPath, 'utf8');

  function makeDomSandbox() {
    const appended = [];
    const pendingNodes = [];
    const makeEl = (tag) => {
      const listeners = {};
      return {
        tagName: tag.toUpperCase(),
        rel: '',
        href: '',
        src: '',
        async: false,
        addEventListener(evt, fn) {
          listeners[evt] = listeners[evt] || [];
          listeners[evt].push(fn);
        },
        emit(evt) {
          for (const fn of (listeners[evt] || [])) fn();
        },
      };
    };
    const doc = {
      head: {
        appendChild(el) {
          appended.push(el);
          return el;
        },
      },
      createElement(tag) {
        return makeEl(tag);
      },
      querySelector(sel) {
        if (sel.startsWith('link[href="')) {
          const href = sel.slice('link[href="'.length, -2);
          return appended.find((el) => el.tagName === 'LINK' && el.href === href) || null;
        }
        if (sel.startsWith('script[src="')) {
          const src = sel.slice('script[src="'.length, -2);
          return appended.find((el) => el.tagName === 'SCRIPT' && el.src === src) || null;
        }
        return null;
      },
      querySelectorAll(sel) {
        if (sel === '[data-katex-pending]') {
          return pendingNodes.filter((n) => n.attrs['data-katex-pending'] !== undefined);
        }
        return [];
      },
    };
    const sandbox = { window: {}, document: doc, Promise };
    vm.runInNewContext(code, sandbox, { filename: markdownPath });
    return { sandbox, md: sandbox.window.AilaMarkdown, appended, pendingNodes };
  }

  // 1. Plain text without math must not inject KaTeX CSS or JS
  {
    const { md, appended } = makeDomSandbox();
    const html = md.render('Hello **world** with `code` and $5 price.');
    assert.ok(html.includes('<strong>world</strong>'));
    assert.equal(appended.length, 0, 'Non-math markdown must not trigger KaTeX loading');
  }

  // 2. First math expression triggers single CSS + JS injection and hydrates pending nodes on load
  {
    const { sandbox, md, appended, pendingNodes } = makeDomSandbox();
    const inlineHtml = md.render('Inline $x^2$ and $y^2$');
    const blockHtml = md.render('$$\na^2 + b^2 = c^2\n$$');

    assert.ok(inlineHtml.includes('data-katex-pending="inline"'), `Expected pending inline attr: ${inlineHtml}`);
    assert.ok(blockHtml.includes('data-katex-pending="block"'), `Expected pending block attr: ${blockHtml}`);

    const links = appended.filter((el) => el.tagName === 'LINK');
    const scripts = appended.filter((el) => el.tagName === 'SCRIPT');
    assert.equal(links.length, 1, 'Expected exactly one KaTeX stylesheet injection');
    assert.equal(links[0].href, '/vendor/katex/katex.min.css');
    assert.equal(scripts.length, 1, 'Expected exactly one KaTeX script injection');
    assert.equal(scripts[0].src, '/vendor/katex/katex.min.js');

    // Simulate DOM nodes waiting for hydration
    const makePendingNode = (mode, tex) => ({
      attrs: { 'data-katex-pending': mode },
      innerHTML: '<code class="md-math-fallback">' + tex + '</code>',
      getAttribute(k) { return this.attrs[k]; },
      removeAttribute(k) { delete this.attrs[k]; },
      querySelector(sel) { return sel === 'code.md-math-fallback' ? { textContent: tex } : null; },
    });
    const inlineNode = makePendingNode('inline', 'x^2');
    const blockNode = makePendingNode('block', 'a^2 + b^2 = c^2');
    pendingNodes.push(inlineNode, blockNode);

    const katexPath = path.join(repoRoot, 'src', 'server', 'webui', 'vendor', 'katex', 'katex.min.js');
    sandbox.window.katex = require(katexPath);
    scripts[0].emit('load');

    assert.equal(inlineNode.attrs['data-katex-pending'], undefined, 'Inline pending attr must be cleared');
    assert.ok(inlineNode.innerHTML.includes('class="katex"'), 'Inline node must be upgraded to KaTeX');
    assert.equal(blockNode.attrs['data-katex-pending'], undefined, 'Block pending attr must be cleared');
    assert.ok(blockNode.innerHTML.includes('class="katex-display"'), 'Block node must be upgraded to display KaTeX');

    // Subsequent render must be synchronous and not inject any new tags
    const syncHtml = md.render('Next $z^3$');
    assert.ok(syncHtml.includes('class="katex"'));
    assert.ok(!syncHtml.includes('data-katex-pending'));
    assert.equal(appended.length, 2, 'No extra link/script tags should be appended after load');
  }

  // 3. Script load error resets loader state so a subsequent retry can succeed
  {
    const { md, appended } = makeDomSandbox();
    md.render('Formula $e^{i\\pi}+1=0$');
    const firstScript = appended.find((el) => el.tagName === 'SCRIPT');
    assert.ok(firstScript);
    firstScript.emit('error');
    // Remove failed script from mocked DOM and retry
    appended.splice(appended.indexOf(firstScript), 1);
    md.render('Retry $x+1$');
    const retryScripts = appended.filter((el) => el.tagName === 'SCRIPT');
    assert.equal(retryScripts.length, 1, 'Loader must allow retry after script error');
  }
}

runThinkStateEquivalenceTests();
runBoundaryScannerEquivalenceTests();
runLiveNormalizationAndReuseTests();
runMathAccessibilityTests();
runLazyKatexLoaderTests();
runMicroBenchmark();
console.log('All webui streaming scanner tests passed.');
