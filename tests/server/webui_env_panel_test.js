#!/usr/bin/env node
'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const repoRoot = path.resolve(__dirname, '..', '..');
const i18nPath = path.join(repoRoot, 'src', 'server', 'webui', 'i18n.js');
const extrasPath = path.join(repoRoot, 'src', 'server', 'webui', 'extras.js');

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function unescapeHtml(str) {
  return String(str)
    .replace(/&#39;/g, "'")
    .replace(/&quot;/g, '"')
    .replace(/&gt;/g, '>')
    .replace(/&lt;/g, '<')
    .replace(/&amp;/g, '&');
}

function createFakeElement(id = '') {
  const listeners = new Map();
  return {
    id,
    tagName: 'DIV',
    value: '',
    dataset: {},
    innerHTML: '',
    textContent: '',
    isConnected: true,
    classList: {
      add() {},
      remove() {},
      toggle() {},
      contains() { return false; },
    },
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    },
    dispatchEvent(ev) {
      for (const fn of (listeners.get(ev.type) || [])) fn(ev);
    },
    closest() { return null; },
    querySelector() { return null; },
    querySelectorAll() { return []; },
    getAttribute() { return null; },
    setAttribute() {},
    hasAttribute() { return false; },
    focus() {},
    contains() { return false; },
  };
}

function createHarness(initialCfg) {
  const i18nCode = fs.readFileSync(i18nPath, 'utf8');
  const extrasCode = fs.readFileSync(extrasPath, 'utf8');

  let currentCfg = initialCfg;
  let lastRenderedHtml = '';
  const banners = [];
  const elements = new Map();

  const formBody = createFakeElement('config-form-body');
  const configModal = createFakeElement('config-modal');
  const keyInput = createFakeElement('env-custom-key-input');
  const valInput = createFakeElement('env-custom-val-input');

  elements.set('config-form-body', formBody);
  elements.set('config-modal', configModal);
  elements.set('env-custom-key-input', keyInput);
  elements.set('env-custom-val-input', valInput);

  function syncInputsFromHtml(html) {
    const keyMatch = html.match(/<input\b[^>]*\bid="env-custom-key-input"[^>]*\bvalue="([^"]*)"/);
    const valMatch = html.match(/<input\b[^>]*\bid="env-custom-val-input"[^>]*\bvalue="([^"]*)"/);
    keyInput.value = keyMatch ? unescapeHtml(keyMatch[1]) : '';
    valInput.value = valMatch ? unescapeHtml(valMatch[1]) : '';
  }

  let envSection = createFakeElement('cfg-env-section');
  envSection.replaceWith = (nextNode) => {
    lastRenderedHtml = nextNode.html;
    syncInputsFromHtml(lastRenderedHtml);
    envSection = createFakeElement('cfg-env-section');
    envSection.replaceWith = (n) => {
      lastRenderedHtml = n.html;
      syncInputsFromHtml(lastRenderedHtml);
    };
    elements.set('cfg-env-section', envSection);
  };
  elements.set('cfg-env-section', envSection);

  const storage = new Map();
  const document = {
    activeElement: null,
    documentElement: { lang: 'en' },
    title: '',
    getElementById(id) {
      return elements.has(id) ? elements.get(id) : null;
    },
    querySelector() { return null; },
    querySelectorAll() { return []; },
    addEventListener() {},
    createElement() {
      const wrapper = {
        _html: '',
        set innerHTML(v) {
          this._html = String(v);
        },
        get innerHTML() {
          return this._html;
        },
        get firstElementChild() {
          return { id: 'cfg-env-section', html: this._html };
        },
      };
      return wrapper;
    },
  };

  const sandbox = {
    window: {
      AilaMarkdown: { escapeHtml },
      addEventListener() {},
    },
    document,
    navigator: { language: 'en-US' },
    localStorage: {
      getItem(k) { return storage.has(k) ? storage.get(k) : null; },
      setItem(k, v) { storage.set(k, String(v)); },
    },
    setTimeout() { return 1; },
    clearTimeout() {},
    setInterval() { return 1; },
    clearInterval() {},
    fetch() { throw new Error('unexpected fetch'); },
    console,
    Math,
    Number,
    String,
    Boolean,
    Array,
    Object,
    Map,
    Set,
    Date,
    RegExp,
    Error,
    Promise,
  };

  vm.runInNewContext(i18nCode, sandbox, { filename: i18nPath });
  vm.runInNewContext(extrasCode, sandbox, { filename: extrasPath });

  const i18n = sandbox.window.AilaI18n;
  const extras = sandbox.window.AilaExtras;
  assert.ok(i18n, 'AilaI18n must be attached');
  assert.ok(extras, 'AilaExtras must be attached');

  extras.init({
    getConfigData: () => currentCfg,
    showConfigBanner: (kind, msg) => banners.push({ kind, msg }),
  });

  function render(cfg = currentCfg) {
    currentCfg = cfg;
    lastRenderedHtml = extras.renderConfigExtraHtml(currentCfg);
    syncInputsFromHtml(lastRenderedHtml);
    return lastRenderedHtml;
  }

  function clickSelector(selector, dataset = {}) {
    const target = {
      dataset,
      closest(sel) {
        if (sel === selector) return target;
        if (sel === '[data-env-tier]' && Object.prototype.hasOwnProperty.call(dataset, 'envTier')) return target;
        if (sel === '.env-group-tab' && Object.prototype.hasOwnProperty.call(dataset, 'envGroup')) return target;
        if (sel === '.env-clear-btn' && Object.prototype.hasOwnProperty.call(dataset, 'envClear')) return target;
        return null;
      },
    };
    formBody.dispatchEvent({ type: 'click', target });
    return lastRenderedHtml;
  }

  function typeInput(id, value) {
    if (id === 'env-custom-key-input') keyInput.value = value;
    if (id === 'env-custom-val-input') valInput.value = value;
    const target = {
      id,
      value,
      closest() { return null; },
    };
    formBody.dispatchEvent({ type: 'input', target });
    return lastRenderedHtml;
  }

  return {
    i18n,
    extras,
    banners,
    keyInput,
    valInput,
    render,
    getHtml: () => lastRenderedHtml,
    setConfig: (cfg) => { currentCfg = cfg; },
    clickTier: (tier) => clickSelector('[data-env-tier]', { envTier: tier }),
    clickGroup: (group) => clickSelector('.env-group-tab', { envGroup: group }),
    clickClear: (key) => clickSelector('.env-clear-btn', { envClear: key }),
    clickCustomAdd: () => clickSelector('#env-custom-add-btn'),
    typeSearch: (val) => typeInput('env-search-input', val),
    typeCustomKey: (val) => typeInput('env-custom-key-input', val),
    typeCustomVal: (val) => typeInput('env-custom-val-input', val),
  };
}

function parseTierTabs(html) {
  const tabs = {};
  const re = /<button\b[^>]*class="[^"]*\benv-tier-tab\b([^"]*)"[^>]*data-env-tier="([^"]+)"[^>]*>([^<]*)<\/button>/g;
  let m;
  while ((m = re.exec(html)) !== null) {
    tabs[m[2]] = {
      active: m[1].includes('btn-active'),
      label: unescapeHtml(m[3]),
    };
  }
  return tabs;
}

function parseCardKeys(html) {
  const keys = [];
  const re = /data-env-card="([^"]+)"/g;
  let m;
  while ((m = re.exec(html)) !== null) {
    keys.push(unescapeHtml(m[1]));
  }
  return keys;
}

function parseSwitchPrompt(html) {
  const hintMatch = html.match(/<div class="muted env-empty-hint"[^>]*>([\s\S]*?)<\/div>/);
  if (!hintMatch) return null;
  const inner = hintMatch[1];
  const btnMatch = inner.match(/<button\b[^>]*class="[^"]*\benv-tier-switch-btn\b[^"]*"[^>]*data-env-tier="([^"]+)"[^>]*>([^<]*)<\/button>/);
  return {
    text: unescapeHtml(inner.replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ').trim()),
    targetTier: btnMatch ? btnMatch[1] : null,
    buttonLabel: btnMatch ? unescapeHtml(btnMatch[2]) : null,
  };
}

function makeSampleConfig({ activeEnv = {}, savedEnv = {} } = {}) {
  return {
    active: { restart_required: { env: activeEnv } },
    saved: { restart_required: { env: savedEnv } },
    active_env_effective: {},
    env_catalog: [
      { key: 'AILA_STD_VRAM', tier: 'standard', group: 'MEMORY', type: 'int', default_val: '0', description: 'VRAM budget cap' },
      { key: 'AILA_STD_KV', tier: 'standard', group: 'KV_CACHE', type: 'string', default_val: 'bf16', description: 'KV cache dtype' },
      { key: 'AILA_EXP_DFLASH', tier: 'experimental', group: 'SPECULATIVE', type: 'bool', default_val: '0', description: 'Enable DFlash2 drafter' },
      { key: 'AILA_EXP_SHARED', tier: 'experimental', group: 'MOE', type: 'int', default_val: '4', description: 'Shared token marker' },
      { key: 'AILA_TEST_SHARED', tier: 'test', group: 'DIAG', type: 'bool', default_val: '0', description: 'Shared token diagnostic' },
      { key: 'AILA_TEST_ONLY', tier: 'test', group: 'DIAG', type: 'bool', default_val: '0', description: 'Internal test probe' },
    ],
  };
}

function testPerTierSearchCountsAndDefaultStandard() {
  const h = createHarness(makeSampleConfig());
  const initialHtml = h.render();

  const initialTabs = parseTierTabs(initialHtml);
  assert.equal(initialTabs.standard.active, true, 'Standard must remain the default active tier');
  assert.equal(initialTabs.standard.label, 'Standard (2)');
  assert.equal(initialTabs.experimental.label, 'Experimental (2)');
  assert.equal(initialTabs.test.label, 'Test (2)');
  assert.equal(initialTabs.all.label, 'All Tiers (6)');
  assert.deepEqual(parseCardKeys(initialHtml), ['AILA_STD_VRAM', 'AILA_STD_KV']);

  // Search matching only Experimental tier
  const expSearchHtml = h.typeSearch('dflash');
  const expTabs = parseTierTabs(expSearchHtml);
  assert.equal(expTabs.standard.active, true);
  assert.equal(expTabs.standard.label, 'Standard (0/2)');
  assert.equal(expTabs.experimental.label, 'Experimental (1/2)');
  assert.equal(expTabs.test.label, 'Test (0/2)');
  assert.equal(expTabs.all.label, 'All Tiers (1/6)');
  assert.deepEqual(parseCardKeys(expSearchHtml), []);

  const prompt = parseSwitchPrompt(expSearchHtml);
  assert.ok(prompt, 'Empty search result with matches in another tier must show switch prompt');
  assert.equal(prompt.targetTier, 'experimental');
  assert.equal(prompt.buttonLabel, 'Switch to Experimental');
  assert.match(prompt.text, /1 match\(es\) found in Experimental/);

  // Clicking the one-click switch button switches to Experimental and reveals the card
  const afterSwitchHtml = h.clickTier(prompt.targetTier);
  const afterTabs = parseTierTabs(afterSwitchHtml);
  assert.equal(afterTabs.experimental.active, true);
  assert.deepEqual(parseCardKeys(afterSwitchHtml), ['AILA_EXP_DFLASH']);

  // Clearing search restores total-only counts
  const clearedHtml = h.typeSearch('');
  const clearedTabs = parseTierTabs(clearedHtml);
  assert.equal(clearedTabs.standard.label, 'Standard (2)');
  assert.equal(clearedTabs.experimental.label, 'Experimental (2)');
  assert.equal(clearedTabs.test.label, 'Test (2)');
  assert.equal(clearedTabs.all.label, 'All Tiers (6)');
}

function testMultiTierSwitchPromptAndFallback() {
  const h = createHarness(makeSampleConfig());
  h.render();

  // Matches both Experimental and Test, 0 in Standard -> recommend All Tiers
  const multiHtml = h.typeSearch('shared');
  const multiTabs = parseTierTabs(multiHtml);
  assert.equal(multiTabs.standard.label, 'Standard (0/2)');
  assert.equal(multiTabs.experimental.label, 'Experimental (1/2)');
  assert.equal(multiTabs.test.label, 'Test (1/2)');
  assert.equal(multiTabs.all.label, 'All Tiers (2/6)');

  const multiPrompt = parseSwitchPrompt(multiHtml);
  assert.ok(multiPrompt);
  assert.equal(multiPrompt.targetTier, 'all');
  assert.equal(multiPrompt.buttonLabel, 'Switch to All Tiers');
  assert.match(multiPrompt.text, /2 match\(es\) found across other tiers/);

  // Clicking switch to All Tiers reveals both cards
  const allHtml = h.clickTier(multiPrompt.targetTier);
  assert.equal(parseTierTabs(allHtml).all.active, true);
  assert.deepEqual(parseCardKeys(allHtml), ['AILA_EXP_SHARED', 'AILA_TEST_SHARED']);

  // Search matching nothing anywhere -> fallback to cfgEnvEmptyTierHint without switch button
  const noneHtml = h.typeSearch('does_not_exist_anywhere');
  const nonePrompt = parseSwitchPrompt(noneHtml);
  assert.ok(nonePrompt);
  assert.equal(nonePrompt.targetTier, null);
  assert.equal(nonePrompt.text, h.i18n.t('cfgEnvEmptyTierHint'));
}

function testNonStandardOverrideIncludedInStandardCounts() {
  const h = createHarness(makeSampleConfig({
    activeEnv: { AILA_EXP_DFLASH: '1' },
    savedEnv: { AILA_EXP_DFLASH: '1', AILA_TEST_ONLY: '1' },
  }));
  const initialHtml = h.render();

  const initialTabs = parseTierTabs(initialHtml);
  assert.equal(initialTabs.standard.label, 'Standard (4)');
  assert.deepEqual(parseCardKeys(initialHtml), [
    'AILA_STD_VRAM',
    'AILA_STD_KV',
    'AILA_EXP_DFLASH',
    'AILA_TEST_ONLY',
  ]);

  // Search for overridden experimental key -> Standard shows 1/4 and renders card
  const searchHtml = h.typeSearch('dflash');
  const searchTabs = parseTierTabs(searchHtml);
  assert.equal(searchTabs.standard.label, 'Standard (1/4)');
  assert.equal(searchTabs.experimental.label, 'Experimental (1/2)');
  assert.equal(searchTabs.all.label, 'All Tiers (1/6)');
  assert.deepEqual(parseCardKeys(searchHtml), ['AILA_EXP_DFLASH']);
}

function testGroupFilterHiddenMatchDoesNotRecommendActiveTierAndResetsOnSwitch() {
  const h = createHarness(makeSampleConfig());
  h.render();

  // Filter Standard to MEMORY group, then search for KV (matches Standard/KV_CACHE only)
  h.clickGroup('MEMORY');
  const hiddenInActiveHtml = h.typeSearch('kv');
  assert.deepEqual(parseCardKeys(hiddenInActiveHtml), []);
  const activePrompt = parseSwitchPrompt(hiddenInActiveHtml);
  assert.ok(activePrompt);
  assert.equal(activePrompt.targetTier, null, 'Must not recommend switching to the already active tier');
  assert.equal(activePrompt.text, h.i18n.t('cfgEnvEmptyTierHint'));

  // Now search for 'dflash' while still on Standard + MEMORY -> recommends Experimental
  const crossTierHtml = h.typeSearch('dflash');
  const crossPrompt = parseSwitchPrompt(crossTierHtml);
  assert.ok(crossPrompt);
  assert.equal(crossPrompt.targetTier, 'experimental');

  // Switch to Experimental -> group resets to ALL so the match is visible
  const switchedHtml = h.clickTier('experimental');
  assert.deepEqual(parseCardKeys(switchedHtml), ['AILA_EXP_DFLASH']);

  // Also test switching from Standard+MEMORY to All Tiers (where MEMORY also exists as a group)
  h.clickTier('standard');
  h.clickGroup('MEMORY');
  const multiHtml = h.typeSearch('shared');
  assert.equal(parseSwitchPrompt(multiHtml).targetTier, 'all');
  const switchedAllHtml = h.clickTier('all');
  assert.deepEqual(parseCardKeys(switchedAllHtml), ['AILA_EXP_SHARED', 'AILA_TEST_SHARED']);
}

function testCustomDraftPersistenceAndClearing() {
  const h = createHarness(makeSampleConfig());
  h.render();

  // Enter unsaved custom draft with special HTML chars
  h.typeCustomKey('MY_CUSTOM_FLAG');
  h.typeCustomVal('val="a&b"');

  // Search re-render preserves custom drafts
  const afterSearchHtml = h.typeSearch('dflash');
  assert.equal(h.keyInput.value, 'MY_CUSTOM_FLAG');
  assert.equal(h.valInput.value, 'val="a&b"');
  assert.match(afterSearchHtml, /id="env-custom-key-input"[^>]*value="MY_CUSTOM_FLAG"/);
  assert.match(afterSearchHtml, /id="env-custom-val-input"[^>]*value="val=&quot;a&amp;b&quot;"/);

  // Tier and group tab switches preserve custom drafts
  h.clickTier('experimental');
  assert.equal(h.keyInput.value, 'MY_CUSTOM_FLAG');
  assert.equal(h.valInput.value, 'val="a&b"');
  h.clickGroup('SPECULATIVE');
  assert.equal(h.keyInput.value, 'MY_CUSTOM_FLAG');
  assert.equal(h.valInput.value, 'val="a&b"');

  // Unsaved drafts must not leak into collectConfigExtra payload
  const payloadBefore = { restart_required: {} };
  h.extras.collectConfigExtra(payloadBefore);
  assert.deepEqual({ ...payloadBefore.restart_required.env }, {});

  // Invalid add attempt preserves drafts and reports banner error
  h.typeCustomKey('BAD KEY');
  h.clickCustomAdd();
  assert.equal(h.banners.length, 1);
  assert.equal(h.banners[0].kind, 'err');
  assert.equal(h.keyInput.value, 'BAD KEY');
  assert.equal(h.valInput.value, 'val="a&b"');

  // Valid add moves entry into draftEnv and clears both custom draft fields
  h.typeCustomKey('MY_CUSTOM_FLAG');
  h.clickCustomAdd();
  assert.equal(h.keyInput.value, '');
  assert.equal(h.valInput.value, '');
  const payloadAfter = { restart_required: {} };
  h.extras.collectConfigExtra(payloadAfter);
  assert.deepEqual({ ...payloadAfter.restart_required.env }, { MY_CUSTOM_FLAG: 'val="a&b"' });

  // Drafts are cleared on modal/config reload (onConfigLoaded -> syncEnvStateFromConfig)
  h.typeCustomKey('UNSAVED_DRAFT');
  h.typeCustomVal('123');
  const freshCfg = makeSampleConfig();
  h.extras.onConfigLoaded(freshCfg);
  h.render(freshCfg);
  assert.equal(h.keyInput.value, '');
  assert.equal(h.valInput.value, '');
}

function testI18nEnAndZhParity() {
  const h = createHarness(makeSampleConfig());
  h.render();

  const keys = [
    'cfgEnvEmptyTierHint',
    'cfgEnvEmptyOtherTierFmt',
    'cfgEnvEmptyMultiTierFmt',
    'cfgEnvSwitchTierBtnFmt',
  ];

  h.i18n.setLang('en');
  for (const k of keys) {
    const val = h.i18n.t(k, { count: 3, tier: 'Experimental' });
    assert.notEqual(val, k, `Missing EN i18n key: ${k}`);
  }

  h.i18n.setLang('zh');
  for (const k of keys) {
    const val = h.i18n.t(k, { count: 3, tier: '实验' });
    assert.notEqual(val, k, `Missing ZH i18n key: ${k}`);
  }

  // Verify ZH prompt rendering in DOM
  const zhHtml = h.typeSearch('dflash');
  const zhPrompt = parseSwitchPrompt(zhHtml);
  assert.ok(zhPrompt);
  assert.equal(zhPrompt.targetTier, 'experimental');
  assert.equal(zhPrompt.buttonLabel, '切换到实验');
  assert.match(zhPrompt.text, /在「实验」中找到 1 项匹配/);
}

testPerTierSearchCountsAndDefaultStandard();
testMultiTierSwitchPromptAndFallback();
testNonStandardOverrideIncludedInStandardCounts();
testGroupFilterHiddenMatchDoesNotRecommendActiveTierAndResetsOnSwitch();
testCustomDraftPersistenceAndClearing();
testI18nEnAndZhParity();
console.log('All webui env panel tests passed.');
