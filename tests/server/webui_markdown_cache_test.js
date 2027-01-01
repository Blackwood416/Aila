#!/usr/bin/env node
'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const repoRoot = path.resolve(__dirname, '..', '..');
const markdownPath = path.join(repoRoot, 'src', 'server', 'webui', 'markdown.js');

function loadMarkdownSandbox(windowOverrides = {}) {
  const code = fs.readFileSync(markdownPath, 'utf8');
  const sandbox = { window: { ...windowOverrides } };
  vm.runInNewContext(code, sandbox, { filename: markdownPath });
  assert.ok(sandbox.window.AilaMarkdown, 'AilaMarkdown must be attached to window');
  return sandbox;
}

function testCacheHitAndEmptyHandling() {
  let katexCalls = 0;
  const sandbox = loadMarkdownSandbox({
    katex: {
      renderToString(tex, opts) {
        katexCalls++;
        return `<span class="katex-mock" data-display="${opts.displayMode ? '1' : '0'}">${tex}</span>`;
      },
    },
    AilaI18n: {
      t(key) {
        if (key === 'mathBlockLabel') return 'Display math formula';
        if (key === 'copy') return 'Copy';
        return key;
      },
    },
  });
  const md = sandbox.window.AilaMarkdown;

  const sample = '# Heading\n\nInline $a+b$ and block:\n\n$$\nx^2 + y^2 = z^2\n$$\n\n```js\nconst n = 42;\n```';
  const first = md.render(sample);
  assert.equal(katexCalls, 2, 'Initial render should invoke KaTeX for inline and display math');
  assert.ok(first.startsWith('<div class="md-body">') && first.endsWith('</div>'));
  assert.ok(first.includes('aria-label="Display math formula"'));
  assert.ok(first.includes('>Copy</button>'));

  const second = md.render(sample);
  assert.equal(second, first, 'Cached render must return identical HTML');
  assert.equal(katexCalls, 2, 'Repeat render must hit cache and skip KaTeX work');

  assert.equal(md.render(''), '', 'Empty string should return empty output');
  assert.equal(md.render(null), '', 'Null should return empty output');
  assert.equal(md.render(undefined), '', 'Undefined should return empty output');

  const third = md.render(sample);
  assert.equal(third, first);
  assert.equal(katexCalls, 2, 'Empty/falsy inputs must not disturb cached entries');
}

function testLruEvictionAboveCapacity() {
  let katexCalls = 0;
  const sandbox = loadMarkdownSandbox({
    katex: {
      renderToString(tex) {
        katexCalls++;
        return `<span class="katex-mock">${tex}</span>`;
      },
    },
  });
  const md = sandbox.window.AilaMarkdown;
  const capacity = 256;

  const entries = [];
  for (let i = 0; i <= capacity; i++) {
    entries.push(`$$\nx_{${i}}\n$$`);
  }

  for (let i = 0; i < capacity; i++) {
    const html = md.render(entries[i]);
    assert.ok(html.includes(`x_{${i}}`));
  }
  assert.equal(katexCalls, capacity, 'Filling cache to capacity should invoke KaTeX once per entry');

  // Touch entry 0 so it becomes most recently used; entry 1 is now least recently used.
  md.render(entries[0]);
  assert.equal(katexCalls, capacity, 'Re-reading entry 0 should be a cache hit');

  // Empty string should not evict entry 1.
  assert.equal(md.render(''), '');

  // Inserting entry 256 must evict entry 1 (LRU), keeping entry 0.
  md.render(entries[capacity]);
  assert.equal(katexCalls, capacity + 1, 'Inserting entry above capacity should render once');

  // Entry 0 must still be cached.
  md.render(entries[0]);
  assert.equal(katexCalls, capacity + 1, 'Recently used entry 0 must survive eviction');

  // Entry 1 must have been evicted and require re-rendering.
  md.render(entries[1]);
  assert.equal(katexCalls, capacity + 2, 'Least recently used entry 1 must be evicted above capacity');
}

function testCacheKeySeparationByKatexAndLanguage() {
  let katexCalls = 0;
  let lang = 'en';
  const labels = {
    en: { mathBlockLabel: 'Display math formula', copy: 'Copy' },
    zh: { mathBlockLabel: '独立数学公式', copy: '复制' },
  };
  const sandbox = loadMarkdownSandbox({
    AilaI18n: {
      t(key) {
        return (labels[lang] && labels[lang][key]) || key;
      },
    },
  });
  const md = sandbox.window.AilaMarkdown;
  const sample = '$$\nE = mc^2\n$$\n\n```py\nreturn 1\n```';

  // 1. Before KaTeX loads: fallback HTML.
  const fallbackEn = md.render(sample);
  assert.ok(fallbackEn.includes('md-math-fallback'), 'Without KaTeX, render must emit fallback markup');
  assert.ok(fallbackEn.includes('aria-label="Display math formula"'));
  assert.ok(fallbackEn.includes('>Copy</button>'));

  // 2. After KaTeX loads: must not return stale fallback HTML.
  sandbox.window.katex = {
    renderToString(tex) {
      katexCalls++;
      return `<span class="katex-rendered">${tex}</span>`;
    },
  };
  const katexEn = md.render(sample);
  assert.ok(katexEn.includes('katex-rendered'), 'After KaTeX loads, render must bypass fallback cache entry');
  assert.ok(!katexEn.includes('md-math-fallback'));
  assert.equal(katexCalls, 1);

  // Repeat call with KaTeX + English hits cache.
  assert.equal(md.render(sample), katexEn);
  assert.equal(katexCalls, 1);

  // 3. Language switch to Chinese: must separate cache key for mathBlockLabel() and copyButtonLabel().
  lang = 'zh';
  const katexZh = md.render(sample);
  assert.ok(katexZh.includes('aria-label="独立数学公式"'), 'Language switch must update mathBlockLabel aria-label');
  assert.ok(katexZh.includes('>复制</button>'), 'Language switch must update code copy button label');
  assert.equal(katexCalls, 2);

  // Repeat call in Chinese hits cache.
  assert.equal(md.render(sample), katexZh);
  assert.equal(katexCalls, 2);

  // Switching back to English hits the cached English entry without re-running KaTeX.
  lang = 'en';
  assert.equal(md.render(sample), katexEn);
  assert.equal(katexCalls, 2);
}

testCacheHitAndEmptyHandling();
testLruEvictionAboveCapacity();
testCacheKeySeparationByKatexAndLanguage();
console.log('All webui markdown cache tests passed.');
