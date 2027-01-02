#!/usr/bin/env node
'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const repoRoot = path.resolve(__dirname, '..', '..');
const markdownPath = path.join(repoRoot, 'src', 'server', 'webui', 'markdown.js');

function loadMarkdownApi(windowOverrides = {}) {
  const code = fs.readFileSync(markdownPath, 'utf8');
  const sandbox = { window: { ...windowOverrides } };
  vm.runInNewContext(code, sandbox, { filename: markdownPath });
  assert.ok(sandbox.window.AilaMarkdown, 'AilaMarkdown must be attached to window');
  return sandbox.window.AilaMarkdown;
}

function testLinksProtectedFromTrailingUnderscores() {
  const md = loadMarkdownApi();

  const withTrailingUnderscore = md.renderBlocksHtml(
    'See [docs](https://example.com/guide) and check _important_ or foo_bar_.'
  );
  assert.equal(
    withTrailingUnderscore,
    '<p>See <a href="https://example.com/guide" target="_blank" rel="noopener noreferrer">docs</a> and check <em>important</em> or foo_bar_.</p>'
  );

  const multipleLinks = md.renderBlocksHtml(
    '[A](https://example.com/a) and [B](https://example.com/b) with _tail_'
  );
  assert.equal(
    multipleLinks,
    '<p><a href="https://example.com/a" target="_blank" rel="noopener noreferrer">A</a> and <a href="https://example.com/b" target="_blank" rel="noopener noreferrer">B</a> with <em>tail</em></p>'
  );
}

function testLinkUrlsProtectedFromEmphasisAndStrikethrough() {
  const md = loadMarkdownApi();

  const dunderUrl = md.renderBlocksHtml('[Init](https://example.com/pkg/__init__.py)');
  assert.equal(
    dunderUrl,
    '<p><a href="https://example.com/pkg/__init__.py" target="_blank" rel="noopener noreferrer">Init</a></p>'
  );

  const underscoreUrl = md.renderBlocksHtml('[Internal](https://example.com/_internal_/api)');
  assert.equal(
    underscoreUrl,
    '<p><a href="https://example.com/_internal_/api" target="_blank" rel="noopener noreferrer">Internal</a></p>'
  );

  const tildeUrl = md.renderBlocksHtml('[Draft](https://example.com/docs/~~draft~~/v1)');
  assert.equal(
    tildeUrl,
    '<p><a href="https://example.com/docs/~~draft~~/v1" target="_blank" rel="noopener noreferrer">Draft</a></p>'
  );

  const queryAndEscapes = md.renderBlocksHtml(
    '[Search](https://example.com/search?a=1&b=2&c=x\\_y\\))'
  );
  assert.equal(
    queryAndEscapes,
    '<p><a href="https://example.com/search?a=1&amp;b=2&amp;c=x_y)" target="_blank" rel="noopener noreferrer">Search</a></p>'
  );
}

function testBalancedParenthesisUrls() {
  const md = loadMarkdownApi();

  const wiki = md.renderBlocksHtml(
    'Read [Function](https://en.wikipedia.org/wiki/Function_(mathematics)) now.'
  );
  assert.equal(
    wiki,
    '<p>Read <a href="https://en.wikipedia.org/wiki/Function_(mathematics)" target="_blank" rel="noopener noreferrer">Function</a> now.</p>'
  );

  const nested = md.renderBlocksHtml(
    '[Nested](https://example.com/a(b(c)d)e) and ([Wrapped](https://example.com/f(g))).'
  );
  assert.equal(
    nested,
    '<p><a href="https://example.com/a(b(c)d)e" target="_blank" rel="noopener noreferrer">Nested</a> and (<a href="https://example.com/f(g)" target="_blank" rel="noopener noreferrer">Wrapped</a>).</p>'
  );
}

function testMalformedLinksStayPlainText() {
  const md = loadMarkdownApi();

  const unclosed = md.renderBlocksHtml(
    'Broken [link](https://example.com/foo(bar) stays plain.'
  );
  assert.equal(
    unclosed,
    '<p>Broken [link](https://example.com/foo(bar) stays plain.</p>'
  );

  const withSpace = md.renderBlocksHtml(
    'Space [link](https://example.com/foo bar) stays plain.'
  );
  assert.equal(
    withSpace,
    '<p>Space [link](https://example.com/foo bar) stays plain.</p>'
  );

  const recovery = md.renderBlocksHtml(
    '[broken](https://example.com/a(b) then [ok](https://example.com/c)'
  );
  assert.equal(
    recovery,
    '<p>[broken](https://example.com/a(b) then <a href="https://example.com/c" target="_blank" rel="noopener noreferrer">ok</a></p>'
  );
}

function testFormattedLinkLabelsAndInlinePlaceholders() {
  const md = loadMarkdownApi({
    katex: {
      renderToString(tex) {
        return `<span class="katex-mock">${tex}</span>`;
      },
    },
  });

  const styled = md.renderBlocksHtml(
    '[**bold** and _italic_ and ~~old~~](https://example.com/styled)'
  );
  assert.equal(
    styled,
    '<p><a href="https://example.com/styled" target="_blank" rel="noopener noreferrer"><strong>bold</strong> and <em>italic</em> and <del>old</del></a></p>'
  );

  const codeAndMath = md.renderBlocksHtml(
    '[`__init__` and $x_1$ and \\*lit\\*](https://example.com/__init__)'
  );
  assert.equal(
    codeAndMath,
    '<p><a href="https://example.com/__init__" target="_blank" rel="noopener noreferrer"><code>__init__</code> and <span class="md-math-inline"><span class="katex-mock">x_1</span></span> and *lit*</a></p>'
  );

  const wrappedEmphasis = md.renderBlocksHtml(
    '**[Link](https://example.com/wrap)** and _[Sub](https://example.com/sub)_'
  );
  assert.equal(
    wrappedEmphasis,
    '<p><strong><a href="https://example.com/wrap" target="_blank" rel="noopener noreferrer">Link</a></strong> and <em><a href="https://example.com/sub" target="_blank" rel="noopener noreferrer">Sub</a></em></p>'
  );
}

function testUnsafeUrlsReturnFormattedLabelOnly() {
  const md = loadMarkdownApi();

  const jsScheme = md.renderBlocksHtml('[**click** _here_](javascript:alert(1)) and _after_');
  assert.equal(
    jsScheme,
    '<p><strong>click</strong> <em>here</em> and <em>after</em></p>'
  );
  assert.ok(!jsScheme.includes('<a '));

  const relativeAndAnchor = md.renderBlocksHtml('[Local](/docs/api) and [Top](#top)');
  assert.equal(
    relativeAndAnchor,
    '<p><a href="/docs/api" target="_blank" rel="noopener noreferrer">Local</a> and <a href="#top" target="_blank" rel="noopener noreferrer">Top</a></p>'
  );
}

function testBlockContextsUseProtectedInlineLinks() {
  const md = loadMarkdownApi();

  const sample = [
    '# [Title](https://example.com/__init__) _sub_',
    '',
    '> [Quote](https://example.com/foo_(bar)) and _note_',
    '',
    '- [Item](https://example.com/_internal_) _detail_',
    '',
    '| Col |',
    '| --- |',
    '| [Cell](https://example.com/~~draft~~) _end_ |',
  ].join('\n');

  const html = md.renderBlocksHtml(sample);
  assert.ok(html.includes('<h1><a href="https://example.com/__init__" target="_blank" rel="noopener noreferrer">Title</a> <em>sub</em></h1>'));
  assert.ok(html.includes('<blockquote><a href="https://example.com/foo_(bar)" target="_blank" rel="noopener noreferrer">Quote</a> and <em>note</em></blockquote>'));
  assert.ok(html.includes('<li><a href="https://example.com/_internal_" target="_blank" rel="noopener noreferrer">Item</a> <em>detail</em></li>'));
  assert.ok(html.includes('<td><a href="https://example.com/~~draft~~" target="_blank" rel="noopener noreferrer">Cell</a> <em>end</em></td>'));
}

function testLinkUrlsUnescapeHtmlEntitiesOnce() {
  const md = loadMarkdownApi();

  const wikiApostrophe = md.renderBlocksHtml(
    "[O'Reilly](https://en.wikipedia.org/wiki/O'Reilly_Media)"
  );
  assert.equal(
    wikiApostrophe,
    '<p><a href="https://en.wikipedia.org/wiki/O&#39;Reilly_Media" target="_blank" rel="noopener noreferrer">O&#39;Reilly</a></p>'
  );

  const queryApostrophe = md.renderBlocksHtml(
    "[Search](https://example.com/search?q=l'homme&lang=fr&ref=O'Connor_(author))"
  );
  assert.equal(
    queryApostrophe,
    '<p><a href="https://example.com/search?q=l&#39;homme&amp;lang=fr&amp;ref=O&#39;Connor_(author)" target="_blank" rel="noopener noreferrer">Search</a></p>'
  );

  const quoteBreakout = md.renderBlocksHtml(
    '[Break](https://example.com/a"onclick="alert(1))'
  );
  assert.equal(
    quoteBreakout,
    '<p><a href="https://example.com/a%22onclick=%22alert(1)" target="_blank" rel="noopener noreferrer">Break</a></p>'
  );

  const angleBracketsAndEscapedGt = md.renderBlocksHtml(
    '[Angles](https://example.com/a<b>c\\>d)'
  );
  assert.equal(
    angleBracketsAndEscapedGt,
    '<p><a href="https://example.com/a&lt;b&gt;c&gt;d" target="_blank" rel="noopener noreferrer">Angles</a></p>'
  );

  const literalEntities = md.renderBlocksHtml(
    '[Literal](https://example.com/echo?raw=&#39;&q=&quot;&e=&amp;#39;)'
  );
  assert.equal(
    literalEntities,
    '<p><a href="https://example.com/echo?raw=&amp;#39;&amp;q=&amp;quot;&amp;e=&amp;amp;#39;" target="_blank" rel="noopener noreferrer">Literal</a></p>'
  );

  const unsafeWithApostrophe = md.renderBlocksHtml(
    "[**Bad** _link_](javascript:alert('xss')) and _after_"
  );
  assert.equal(
    unsafeWithApostrophe,
    '<p><strong>Bad</strong> <em>link</em> and <em>after</em></p>'
  );
  assert.ok(!unsafeWithApostrophe.includes('<a '));

  const apostropheWithEmphasisAndParens = md.renderBlocksHtml(
    "[Author](https://example.com/O'Connor/__init__(v1)) and _tail_"
  );
  assert.equal(
    apostropheWithEmphasisAndParens,
    '<p><a href="https://example.com/O&#39;Connor/__init__(v1)" target="_blank" rel="noopener noreferrer">Author</a> and <em>tail</em></p>'
  );
}

function makeKatexDomSandbox({ useParentRemoveChild = false } = {}) {
  const code = fs.readFileSync(markdownPath, 'utf8');
  const headChildren = [];
  const pendingNodes = [];
  const head = {
    children: headChildren,
    appendChild(el) {
      el.parentNode = head;
      headChildren.push(el);
      return el;
    },
    removeChild(el) {
      const idx = headChildren.indexOf(el);
      if (idx !== -1) {
        headChildren.splice(idx, 1);
        el.parentNode = null;
      }
      return el;
    },
  };
  const doc = {
    head,
    createElement(tag) {
      const listeners = {};
      const el = {
        tagName: tag.toUpperCase(),
        parentNode: null,
        addEventListener(evt, fn) {
          (listeners[evt] = listeners[evt] || []).push(fn);
        },
        emit(evt) {
          const fns = listeners[evt] ? listeners[evt].slice() : [];
          listeners[evt] = [];
          for (const fn of fns) fn();
        },
      };
      if (!useParentRemoveChild) {
        el.remove = () => {
          if (el.parentNode) el.parentNode.removeChild(el);
        };
      }
      return el;
    },
    querySelector(sel) {
      const linkMatch = sel.match(/^link\[href="(.+)"\]$/);
      if (linkMatch) {
        return headChildren.find((el) => el.tagName === 'LINK' && el.href === linkMatch[1]) || null;
      }
      const scriptMatch = sel.match(/^script\[src="(.+)"\]$/);
      if (scriptMatch) {
        return headChildren.find((el) => el.tagName === 'SCRIPT' && el.src === scriptMatch[1]) || null;
      }
      return null;
    },
    querySelectorAll(sel) {
      return sel === '[data-katex-pending]' ? pendingNodes : [];
    },
  };
  const sandbox = { window: {}, document: doc, Promise };
  vm.runInNewContext(code, sandbox, { filename: markdownPath });
  assert.ok(sandbox.window.AilaMarkdown, 'AilaMarkdown must be attached to window');
  return { sandbox, md: sandbox.window.AilaMarkdown, headChildren, pendingNodes };
}

async function testKatexScriptAndStylesheetErrorCleanupAndRetry() {
  const { sandbox, md, headChildren, pendingNodes } = makeKatexDomSandbox();

  const p1 = md.ensureKatexLoaded();
  const p1Concurrent = md.ensureKatexLoaded();
  assert.equal(p1, p1Concurrent, 'Concurrent in-flight calls must share the same promise');

  const firstLink = headChildren.find((el) => el.tagName === 'LINK');
  const firstScript = headChildren.find((el) => el.tagName === 'SCRIPT');
  assert.ok(firstLink, 'Expected initial KaTeX link tag in head');
  assert.ok(firstScript, 'Expected initial KaTeX script tag in head');

  // Simulate both stylesheet and script load errors
  firstLink.emit('error');
  assert.equal(
    headChildren.filter((el) => el.tagName === 'LINK').length,
    0,
    'Failed KaTeX stylesheet link must be removed from head'
  );

  firstScript.emit('error');
  const res1 = await p1;
  assert.equal(res1, null, 'Failed KaTeX load must resolve to null');
  assert.equal(
    headChildren.filter((el) => el.tagName === 'SCRIPT').length,
    0,
    'Failed KaTeX script tag must be removed from head'
  );

  // Add a pending math node to verify hydration on retry
  const pendingNode = {
    attrs: { 'data-katex-pending': 'inline' },
    innerHTML: '<code class="md-math-fallback">x^2</code>',
    getAttribute(k) { return this.attrs[k]; },
    removeAttribute(k) { delete this.attrs[k]; },
    querySelector(sel) { return sel === 'code.md-math-fallback' ? { textContent: 'x^2' } : null; },
  };
  pendingNodes.push(pendingNode);

  // Retry must create fresh link + script tags and hydrate pending math on load
  const p2 = md.ensureKatexLoaded();
  assert.notEqual(p2, p1, 'Retry after error must create a new load promise');
  const secondLink = headChildren.find((el) => el.tagName === 'LINK');
  const secondScript = headChildren.find((el) => el.tagName === 'SCRIPT');
  assert.ok(secondLink && secondLink !== firstLink, 'Retry must append a fresh stylesheet link');
  assert.ok(secondScript && secondScript !== firstScript, 'Retry must append a fresh script tag');

  const mockKatex = {
    renderToString(tex) {
      return `<span class="katex">${tex}</span>`;
    },
  };
  sandbox.window.katex = mockKatex;
  secondScript.emit('load');

  const res2 = await p2;
  assert.equal(res2, mockKatex, 'Retry must resolve to loaded window.katex');
  assert.equal(pendingNode.attrs['data-katex-pending'], undefined, 'Pending attribute must be cleared');
  assert.equal(pendingNode.innerHTML, '<span class="katex">x^2</span>', 'Pending math node must hydrate');
}

async function testKatexLoadWithoutWindowKatexRemovesScriptAndAllowsRetry() {
  const { sandbox, md, headChildren } = makeKatexDomSandbox({ useParentRemoveChild: true });

  const p1 = md.ensureKatexLoaded();
  const firstScript = headChildren.find((el) => el.tagName === 'SCRIPT');
  assert.ok(firstScript, 'Expected KaTeX script tag in head');

  // Fire load without setting window.katex
  firstScript.emit('load');
  const res1 = await p1;
  assert.equal(res1, null, 'Load event without window.katex must resolve to null');
  assert.equal(
    headChildren.filter((el) => el.tagName === 'SCRIPT').length,
    0,
    'Script tag must be removed via parentNode.removeChild when window.katex is absent'
  );

  // Retry must inject a new script and succeed when window.katex is present
  const p2 = md.ensureKatexLoaded();
  const secondScript = headChildren.find((el) => el.tagName === 'SCRIPT');
  assert.ok(secondScript && secondScript !== firstScript, 'Retry must append a fresh script tag');

  const mockKatex = { renderToString: (tex) => `<span class="katex">${tex}</span>` };
  sandbox.window.katex = mockKatex;
  secondScript.emit('load');

  const res2 = await p2;
  assert.equal(res2, mockKatex, 'Retry must resolve to window.katex');
}

async function main() {
  testLinksProtectedFromTrailingUnderscores();
  testLinkUrlsProtectedFromEmphasisAndStrikethrough();
  testBalancedParenthesisUrls();
  testMalformedLinksStayPlainText();
  testFormattedLinkLabelsAndInlinePlaceholders();
  testUnsafeUrlsReturnFormattedLabelOnly();
  testBlockContextsUseProtectedInlineLinks();
  testLinkUrlsUnescapeHtmlEntitiesOnce();
  await testKatexScriptAndStylesheetErrorCleanupAndRetry();
  await testKatexLoadWithoutWindowKatexRemovesScriptAndAllowsRetry();
  console.log('All webui markdown link tests passed.');
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
