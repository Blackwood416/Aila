#!/usr/bin/env node
'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const repoRoot = path.resolve(__dirname, '..', '..');
const indexHtmlPath = path.join(repoRoot, 'src', 'server', 'webui', 'index.html');
const i18nPath = path.join(repoRoot, 'src', 'server', 'webui', 'i18n.js');

function createMockElement({ dataset = {}, attrs = {}, textContent = '' } = {}) {
  const attributes = new Map(Object.entries(attrs));
  return {
    dataset: { ...dataset },
    textContent,
    setAttribute(name, value) {
      attributes.set(name, String(value));
    },
    getAttribute(name) {
      return attributes.has(name) ? attributes.get(name) : null;
    },
    hasAttribute(name) {
      return attributes.has(name);
    },
    removeAttribute(name) {
      attributes.delete(name);
    },
  };
}

function loadI18nWithDom({ initialSavedLang = null, navigatorLang = 'en-US', elements = [] } = {}) {
  const code = fs.readFileSync(i18nPath, 'utf8');
  const storage = new Map();
  if (initialSavedLang !== null) {
    storage.set('aila.lang.v1', initialSavedLang);
  }

  const selectorToDatasetKey = {
    '[data-i18n]': 'i18n',
    '[data-i18n-placeholder]': 'i18nPlaceholder',
    '[data-i18n-title]': 'i18nTitle',
    '[data-i18n-aria-label]': 'i18nAriaLabel',
    '[data-i18n-prompt]': 'i18nPrompt',
    '[data-i18n-lang]': 'i18nLang',
  };

  const document = {
    documentElement: { lang: 'en' },
    title: '',
    querySelectorAll(selector) {
      const dsKey = selectorToDatasetKey[selector];
      if (!dsKey) return [];
      return elements.filter((el) => Object.prototype.hasOwnProperty.call(el.dataset, dsKey));
    },
  };

  const sandbox = {
    window: {},
    document,
    navigator: { language: navigatorLang },
    localStorage: {
      getItem(key) {
        return storage.has(key) ? storage.get(key) : null;
      },
      setItem(key, value) {
        storage.set(key, String(value));
      },
    },
  };

  vm.runInNewContext(code, sandbox, { filename: i18nPath });
  assert.ok(sandbox.window.AilaI18n, 'AilaI18n must be attached to window');
  return {
    i18n: sandbox.window.AilaI18n,
    document,
    storage,
  };
}

function testStaticIndexHtmlMarkup() {
  const html = fs.readFileSync(indexHtmlPath, 'utf8');

  assert.match(html, /<html\b[^>]*\blang="en"/, 'Root <html> element must declare lang="en"');

  const btnMatch = html.match(/<button\b([^>]*\bid="lang-btn"[^>]*)>([\s\S]*?)<\/button>/);
  assert.ok(btnMatch, 'index.html must contain #lang-btn button');

  const [, btnAttrs, btnInner] = btnMatch;
  assert.doesNotMatch(
    btnAttrs,
    /\blang=/,
    '#lang-btn itself must not declare lang so its title inherits the document language'
  );
  assert.match(btnAttrs, /\bdata-i18n-title="toggleLang"/, '#lang-btn must keep data-i18n-title="toggleLang"');

  const spanMatch = btnInner.match(/<span\b([^>]*)>([\s\S]*?)<\/span>/);
  assert.ok(spanMatch, '#lang-btn must contain an inner <span> label');

  const [, spanAttrs, spanText] = spanMatch;
  assert.match(spanAttrs, /\bdata-i18n="langLabel"/, 'Language label span must have data-i18n="langLabel"');
  assert.match(spanAttrs, /\bdata-i18n-lang="langLabelLang"/, 'Language label span must have data-i18n-lang="langLabelLang"');
  assert.match(spanAttrs, /\blang="zh-CN"/, 'Language label span must have static lang="zh-CN"');
  assert.equal(spanText.trim(), '中文', 'Language label span must have static text "中文"');
}

function testApplyDomTranslationsAndToggle() {
  const langBtn = createMockElement({
    dataset: { i18nTitle: 'toggleLang' },
  });
  const langLabelSpan = createMockElement({
    dataset: { i18n: 'langLabel', i18nLang: 'langLabelLang' },
    attrs: { lang: 'zh-CN' },
    textContent: '中文',
  });

  const { i18n, document } = loadI18nWithDom({
    navigatorLang: 'en-US',
    elements: [langBtn, langLabelSpan],
  });

  assert.equal(i18n.getLang(), 'en');
  assert.equal(i18n.t('langLabelLang'), 'zh-CN');

  // Initial startup translation in English mode
  i18n.applyDomTranslations();
  assert.equal(document.documentElement.lang, 'en');
  assert.equal(langLabelSpan.textContent, '中文');
  assert.equal(langLabelSpan.getAttribute('lang'), 'zh-CN');
  assert.equal(langBtn.getAttribute('title'), 'Switch language (EN / 中文)');
  assert.equal(langBtn.hasAttribute('lang'), false);

  // Switch to Chinese mode
  i18n.setLang('zh');
  assert.equal(i18n.getLang(), 'zh');
  assert.equal(i18n.t('langLabelLang'), 'en');
  assert.equal(document.documentElement.lang, 'zh-CN');
  assert.equal(langLabelSpan.textContent, 'EN');
  assert.equal(langLabelSpan.getAttribute('lang'), 'en');
  assert.equal(langBtn.getAttribute('title'), '切换语言 (中文 / EN)');
  assert.equal(langBtn.hasAttribute('lang'), false);

  // Switch back to English mode
  i18n.setLang('en');
  assert.equal(i18n.getLang(), 'en');
  assert.equal(document.documentElement.lang, 'en');
  assert.equal(langLabelSpan.textContent, '中文');
  assert.equal(langLabelSpan.getAttribute('lang'), 'zh-CN');
}

function testMissingOrEmptyDataI18nLangRemovesAttribute() {
  const missingKeyEl = createMockElement({
    dataset: { i18nLang: 'nonExistentLangTagKey' },
    attrs: { lang: 'fr' },
  });
  const emptyKeyEl = createMockElement({
    dataset: { i18nLang: '' },
    attrs: { lang: 'de' },
  });
  const protoKeyEl = createMockElement({
    dataset: { i18nLang: 'toString' },
    attrs: { lang: 'ja' },
  });

  const { i18n } = loadI18nWithDom({
    navigatorLang: 'en-US',
    elements: [missingKeyEl, emptyKeyEl, protoKeyEl],
  });

  i18n.applyDomTranslations();
  assert.equal(missingKeyEl.hasAttribute('lang'), false, 'Missing data-i18n-lang key must remove lang attribute');
  assert.equal(emptyKeyEl.hasAttribute('lang'), false, 'Empty data-i18n-lang key must remove lang attribute');
  assert.equal(protoKeyEl.hasAttribute('lang'), false, 'Prototype property name must not be treated as a lang tag');
}

testStaticIndexHtmlMarkup();
testApplyDomTranslationsAndToggle();
testMissingOrEmptyDataI18nLangRemovesAttribute();
console.log('All webui i18n tests passed.');
