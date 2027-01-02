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

testLinksProtectedFromTrailingUnderscores();
testLinkUrlsProtectedFromEmphasisAndStrikethrough();
testBalancedParenthesisUrls();
testMalformedLinksStayPlainText();
testFormattedLinkLabelsAndInlinePlaceholders();
testUnsafeUrlsReturnFormattedLabelOnly();
testBlockContextsUseProtectedInlineLinks();
testLinkUrlsUnescapeHtmlEntitiesOnce();
console.log('All webui markdown link tests passed.');
