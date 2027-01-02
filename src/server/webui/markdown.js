(() => {
  'use strict';

  function escapeHtml(text) {
    return String(text)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  const HTML_UNESCAPE_MAP = {
    '&amp;': '&',
    '&lt;': '<',
    '&gt;': '>',
    '&quot;': '"',
    '&#39;': "'",
  };

  function unescapeHtml(text) {
    return String(text).replace(/&(?:amp|lt|gt|quot|#39);/g, (entity) => HTML_UNESCAPE_MAP[entity]);
  }

  const KW_SET = new Set([
    'const', 'let', 'var', 'function', 'return', 'if', 'else', 'for', 'while', 'do',
    'switch', 'case', 'break', 'continue', 'default', 'try', 'catch', 'finally', 'throw',
    'async', 'await', 'import', 'export', 'from', 'class', 'extends', 'new', 'this',
    'def', 'elif', 'pass', 'lambda', 'yield', 'with', 'as', 'in', 'is', 'not', 'and', 'or',
    'true', 'false', 'null', 'None', 'True', 'False', 'nullptr', 'void', 'int', 'float',
    'double', 'bool', 'char', 'auto', 'struct', 'enum', 'namespace', 'using', 'template',
    'typename', 'public', 'private', 'protected', 'virtual', 'override', 'final', 'static',
    'inline', 'constexpr', 'noexcept', 'sizeof', 'include', 'select', 'where', 'join', 'fn',
    'pub', 'impl', 'match', 'mut', 'crate', 'use', 'mod', 'type', 'interface'
  ]);

  const TOKEN_RE =
    /(\/\*[\s\S]*?\*\/|\/\/[^\n]*|#[^\n]*)|("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`)|\b(\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|0x[0-9a-fA-F]+)\b|\b([A-Za-z_]\w*)\b/g;

  function highlightCode(code) {
    let out = '';
    let last = 0;
    TOKEN_RE.lastIndex = 0;
    let m;
    while ((m = TOKEN_RE.exec(code)) !== null) {
      if (m.index > last) out += escapeHtml(code.slice(last, m.index));
      if (m[1]) out += '<span class="tok-cm">' + escapeHtml(m[1]) + '</span>';
      else if (m[2]) out += '<span class="tok-str">' + escapeHtml(m[2]) + '</span>';
      else if (m[3]) out += '<span class="tok-num">' + escapeHtml(m[3]) + '</span>';
      else if (m[4]) {
        const w = m[4];
        out += KW_SET.has(w) ? '<span class="tok-kw">' + escapeHtml(w) + '</span>' : escapeHtml(w);
      }
      last = TOKEN_RE.lastIndex;
    }
    if (last < code.length) out += escapeHtml(code.slice(last));
    return out;
  }

  function safeUrl(raw) {
    const trimmed = raw.trim();
    if (/^(https?:\/\/|\/|#)/i.test(trimmed)) return trimmed.replace(/"/g, '%22');
    return null;
  }

  const KATEX_CSS_HREF = '/vendor/katex/katex.min.css';
  const KATEX_JS_SRC = '/vendor/katex/katex.min.js';
  let katexLoadPromise = null;

  function mathBlockLabel() {
    if (typeof window !== 'undefined' && window.AilaI18n && typeof window.AilaI18n.t === 'function') {
      const label = window.AilaI18n.t('mathBlockLabel');
      if (label && label !== 'mathBlockLabel') return escapeHtml(label);
    }
    return 'Display math formula';
  }

  function wrapMathBlock(innerHtml, extraAttrs) {
    return '<div class="md-math-block" tabindex="0" role="region" aria-label="' +
      mathBlockLabel() + '" data-i18n-aria-label="mathBlockLabel"' +
      (extraAttrs ? ' ' + extraAttrs : '') + '>' + innerHtml + '</div>';
  }

  function renderKatexHtml(src, displayMode) {
    return window.katex.renderToString(src, {
      displayMode: Boolean(displayMode),
      throwOnError: false,
      strict: false,
      trust: false,
      output: 'htmlAndMathml',
      errorColor: 'var(--sem-error)',
    });
  }

  function hydratePendingMath(root) {
    if (typeof window === 'undefined' || !window.katex || typeof window.katex.renderToString !== 'function') {
      return 0;
    }
    const scope = root || (typeof document !== 'undefined' ? document : null);
    if (!scope || typeof scope.querySelectorAll !== 'function') return 0;
    const nodes = scope.querySelectorAll('[data-katex-pending]');
    let upgraded = 0;
    for (const node of nodes) {
      const mode = node.getAttribute('data-katex-pending');
      const fallback = (typeof node.querySelector === 'function')
        ? (node.querySelector('code.md-math-fallback') || null)
        : null;
      node.removeAttribute('data-katex-pending');
      if (!fallback) continue;
      const tex = String(fallback.textContent || '').trim();
      if (!tex) continue;
      try {
        node.innerHTML = renderKatexHtml(tex, mode === 'block');
        upgraded++;
      } catch {
        /* keep escaped fallback if KaTeX throws unexpectedly */
      }
    }
    return upgraded;
  }

  function removeElement(el) {
    if (!el) return;
    if (typeof el.remove === 'function') {
      el.remove();
    } else if (el.parentNode && typeof el.parentNode.removeChild === 'function') {
      el.parentNode.removeChild(el);
    }
  }

  function ensureKatexLoaded() {
    if (typeof window !== 'undefined' && window.katex && typeof window.katex.renderToString === 'function') {
      return Promise.resolve(window.katex);
    }
    if (katexLoadPromise) return katexLoadPromise;
    if (typeof document === 'undefined' || !document.head || typeof document.createElement !== 'function') {
      return Promise.resolve(null);
    }

    katexLoadPromise = new Promise((resolve) => {
      const hasSelector = typeof document.querySelector === 'function';
      if (!hasSelector || !document.querySelector('link[href="' + KATEX_CSS_HREF + '"]')) {
        const link = document.createElement('link');
        link.rel = 'stylesheet';
        link.href = KATEX_CSS_HREF;
        if (typeof link.addEventListener === 'function') {
          link.addEventListener('error', () => {
            removeElement(link);
          }, { once: true });
        }
        document.head.appendChild(link);
      }

      let activeScript = null;
      const onReady = () => {
        if (typeof window !== 'undefined' && window.katex && typeof window.katex.renderToString === 'function') {
          hydratePendingMath();
          resolve(window.katex);
        } else {
          removeElement(activeScript);
          katexLoadPromise = null;
          resolve(null);
        }
      };
      const onError = () => {
        removeElement(activeScript);
        katexLoadPromise = null;
        resolve(null);
      };

      const existingScript = hasSelector
        ? document.querySelector('script[src="' + KATEX_JS_SRC + '"]')
        : null;
      if (existingScript) {
        activeScript = existingScript;
        if (typeof existingScript.addEventListener === 'function') {
          existingScript.addEventListener('load', onReady, { once: true });
          existingScript.addEventListener('error', onError, { once: true });
        }
        return;
      }

      const script = document.createElement('script');
      script.src = KATEX_JS_SRC;
      script.async = true;
      activeScript = script;
      if (typeof script.addEventListener === 'function') {
        script.addEventListener('load', onReady, { once: true });
        script.addEventListener('error', onError, { once: true });
      }
      document.head.appendChild(script);
    });

    return katexLoadPromise;
  }

  function renderLatex(tex, displayMode) {
    const src = String(tex || '').trim();
    if (!src) return '';
    if (typeof window !== 'undefined' && window.katex && typeof window.katex.renderToString === 'function') {
      try {
        const html = renderKatexHtml(src, displayMode);
        return displayMode
          ? wrapMathBlock(html)
          : '<span class="md-math-inline">' + html + '</span>';
      } catch {
        /* fall through to escaped fallback */
      }
    }
    ensureKatexLoaded();
    return displayMode
      ? wrapMathBlock('<code class="md-math-fallback">' + escapeHtml(src) + '</code>', 'data-katex-pending="block"')
      : '<span class="md-math-inline" data-katex-pending="inline"><code class="md-math-fallback">' + escapeHtml(src) + '</code></span>';
  }

  function findClosingDelim(str, start, closeDelim) {
    let i = start;
    while (i < str.length) {
      if (str[i] === '\\' && i + 1 < str.length) {
        if (closeDelim.startsWith('\\') && str.startsWith(closeDelim, i)) {
          return i;
        }
        i += 2;
        continue;
      }
      if (str.startsWith(closeDelim, i)) {
        return i;
      }
      if (str[i] === '\n') return -1;
      i++;
    }
    return -1;
  }

  function findInlineDollarClose(str, start) {
    // Reject "$ foo" (leading space after opening $) to avoid currency false positives.
    if (start >= str.length || /\s/.test(str[start]) || str[start] === '$') return -1;
    let i = start;
    while (i < str.length) {
      const ch = str[i];
      if (ch === '\n') return -1;
      if (ch === '\\' && i + 1 < str.length) {
        i += 2;
        continue;
      }
      if (ch === '$') {
        // Closing $ must not be preceded by whitespace, and must not be immediately
        // followed by a digit (e.g. "$5 and $10").
        if (i > start && !/\s/.test(str[i - 1])) {
          const nextCh = i + 1 < str.length ? str[i + 1] : '';
          if (!/\d/.test(nextCh)) {
            return i;
          }
        }
        return -1;
      }
      i++;
    }
    return -1;
  }

  function applyEmphasis(str) {
    return str
      .replace(/\*\*\*((?:[^*\n]|\*(?!\*\*))+?)\*\*\*/g, '<strong><em>$1</em></strong>')
      .replace(/___((?:[^_\n]|_(?!__))+?)___/g, '<strong><em>$1</em></strong>')
      .replace(/\*\*((?:[^*\n]|\*(?!\*))+?)\*\*/g, '<strong>$1</strong>')
      .replace(/__((?:[^_\n]|_(?!_))+?)__/g, '<strong>$1</strong>')
      .replace(/~~([^~\n]+)~~/g, '<del>$1</del>')
      .replace(/(^|[^\w*])\*([^*\n]+)\*(?!\w)/g, '$1<em>$2</em>')
      .replace(/(^|[^\w_])_([^_\n]+)_(?!\w)/g, '$1<em>$2</em>');
  }

  function formatInline(raw) {
    const codeSpans = [];
    const mathSpans = [];
    const escapes = [];

    // Pass 1: isolate inline code spans before math scanning so `$...$` inside
    // backticks can never pair with an earlier currency `$` on the same line.
    let noCode = '';
    let i = 0;
    while (i < raw.length) {
      if (raw[i] === '`') {
        let len = 1;
        while (i + len < raw.length && raw[i + len] === '`') len++;
        let j = i + len;
        let found = -1;
        while (j < raw.length) {
          if (raw[j] === '`') {
            let cLen = 1;
            while (j + cLen < raw.length && raw[j + cLen] === '`') cLen++;
            if (cLen === len) {
              found = j;
              break;
            }
            j += cLen;
          } else {
            if (raw[j] === '\n') break;
            j++;
          }
        }
        if (found !== -1) {
          const code = raw.slice(i + len, found);
          const idx = codeSpans.length;
          codeSpans.push('<code>' + escapeHtml(code) + '</code>');
          noCode += '\x00C' + idx + '\x00';
          i = found + len;
          continue;
        }
        noCode += raw.slice(i, i + len);
        i += len;
        continue;
      }
      if (raw[i] === '\\' && i + 1 < raw.length && raw[i + 1] === '`') {
        const idx = escapes.length;
        escapes.push('`');
        noCode += '\x00E' + idx + '\x00';
        i += 2;
        continue;
      }
      noCode += raw[i];
      i++;
    }

    // Pass 2: extract inline math & remaining backslash escapes.
    let built = '';
    i = 0;
    while (i < noCode.length) {
      const ch = noCode[i];
      if (ch === '\\' && i + 1 < noCode.length && (noCode[i + 1] === '(' || noCode[i + 1] === '[')) {
        const isDisplay = noCode[i + 1] === '[';
        const closeDelim = isDisplay ? '\\]' : '\\)';
        const end = findClosingDelim(noCode, i + 2, closeDelim);
        if (end !== -1) {
          const tex = noCode.slice(i + 2, end);
          if (tex.trim().length > 0 && !tex.includes('\x00C')) {
            const idx = mathSpans.length;
            mathSpans.push(renderLatex(tex, isDisplay));
            built += '\x00M' + idx + '\x00';
            i = end + 2;
            continue;
          }
        }
      }
      if (ch === '$') {
        if (noCode[i + 1] === '$') {
          const end = findClosingDelim(noCode, i + 2, '$$');
          if (end !== -1) {
            const tex = noCode.slice(i + 2, end);
            if (tex.trim().length > 0 && !tex.includes('\x00C')) {
              const idx = mathSpans.length;
              mathSpans.push(renderLatex(tex, true));
              built += '\x00M' + idx + '\x00';
              i = end + 2;
              continue;
            }
          }
        } else {
          // Require opening $ not to be immediately preceded by a word char (e.g. foo$bar)
          const prevCh = i > 0 ? noCode[i - 1] : '';
          if (!/[\w$]/.test(prevCh)) {
            const end = findInlineDollarClose(noCode, i + 1);
            if (end !== -1) {
              const tex = noCode.slice(i + 1, end);
              if (!tex.includes('\x00C')) {
                const idx = mathSpans.length;
                mathSpans.push(renderLatex(tex, false));
                built += '\x00M' + idx + '\x00';
                i = end + 1;
                continue;
              }
            }
          }
        }
      }
      if (ch === '\\' && i + 1 < noCode.length && /[\\`*_{}[\]()#+\-.!|>~$]/.test(noCode[i + 1])) {
        const idx = escapes.length;
        escapes.push(escapeHtml(noCode[i + 1]));
        built += '\x00E' + idx + '\x00';
        i += 2;
        continue;
      }
      built += ch;
      i++;
    }

    let s = escapeHtml(built);
    const links = [];
    let withLinks = '';
    let pos = 0;
    while (pos < s.length) {
      if (s[pos] === '[') {
        const closeBracket = s.indexOf(']', pos + 1);
        if (closeBracket > pos + 1 && s[closeBracket + 1] === '(') {
          const destStart = closeBracket + 2;
          let j = destStart;
          let depth = 0;
          let destEnd = -1;
          while (j < s.length) {
            const ch = s[j];
            if (/\s/.test(ch)) break;
            if (ch === '(') {
              depth++;
            } else if (ch === ')') {
              if (depth === 0) {
                destEnd = j;
                break;
              }
              depth--;
            }
            j++;
          }
          if (destEnd > destStart) {
            const label = s.slice(pos + 1, closeBracket);
            const href = s.slice(destStart, destEnd);
            const resolvedHref = unescapeHtml(
              href.replace(/\x00E(\d+)\x00/g, (_, idx) => escapes[Number(idx)])
            );
            const clean = safeUrl(resolvedHref);
            const formattedLabel = applyEmphasis(label);
            const linkIdx = links.length;
            links.push(clean
              ? '<a href="' + escapeHtml(clean) + '" target="_blank" rel="noopener noreferrer">' + formattedLabel + '</a>'
              : formattedLabel);
            withLinks += '\x00L' + linkIdx + '\x00';
            pos = destEnd + 1;
            continue;
          }
        }
      }
      withLinks += s[pos];
      pos++;
    }
    s = applyEmphasis(withLinks);
    s = s.replace(/\x00L(\d+)\x00/g, (_, idx) => links[Number(idx)]);
    s = s.replace(/\x00E(\d+)\x00/g, (_, idx) => escapes[Number(idx)]);
    s = s.replace(/\x00M(\d+)\x00/g, (_, idx) => mathSpans[Number(idx)]);
    return s.replace(/\x00C(\d+)\x00/g, (_, idx) => codeSpans[Number(idx)]);
  }

  function splitTableRow(line) {
    let s = line.trim();
    if (s.startsWith('|')) s = s.slice(1);
    if (s.endsWith('|')) {
      let bs = 0;
      for (let k = s.length - 2; k >= 0 && s[k] === '\\'; k--) bs++;
      if (bs % 2 === 0) s = s.slice(0, -1);
    }
    const cells = [];
    let cur = '';
    let i = 0;
    while (i < s.length) {
      const ch = s[i];
      if (ch === '\\' && i + 1 < s.length) {
        cur += ch + s[i + 1];
        i += 2;
        continue;
      }
      if (ch === '`') {
        let len = 1;
        while (i + len < s.length && s[i + len] === '`') len++;
        let j = i + len;
        let found = -1;
        while (j < s.length) {
          if (s[j] === '`') {
            let cLen = 1;
            while (j + cLen < s.length && s[j + cLen] === '`') cLen++;
            if (cLen === len) {
              found = j;
              break;
            }
            j += cLen;
          } else {
            j++;
          }
        }
        if (found !== -1) {
          cur += s.slice(i, found + len);
          i = found + len;
          continue;
        }
        cur += s.slice(i, i + len);
        i += len;
        continue;
      }
      if (ch === '|') {
        cells.push(cur.trim());
        cur = '';
        i++;
        continue;
      }
      cur += ch;
      i++;
    }
    cells.push(cur.trim());
    return cells;
  }

  function isTableSep(line) {
    if (!line || !line.includes('|')) return false;
    let inner = line.trim();
    if (inner.startsWith('|')) inner = inner.slice(1);
    if (inner.endsWith('|')) inner = inner.slice(0, -1);
    if (!inner) return false;
    const cells = inner.split('|').map((c) => c.trim());
    return cells.length > 0 && cells.every((c) => /^:?-{1,}:?$/.test(c));
  }

  function parseTableAlignments(sepLine) {
    let inner = sepLine.trim();
    if (inner.startsWith('|')) inner = inner.slice(1);
    if (inner.endsWith('|')) inner = inner.slice(0, -1);
    return inner.split('|').map((raw) => {
      const c = raw.trim();
      const left = c.startsWith(':');
      const right = c.endsWith(':');
      if (left && right) return 'center';
      if (right) return 'right';
      if (left) return 'left';
      return '';
    });
  }

  function matchFenceOpen(line) {
    const m = line.match(/^\s*(`{3,}|~{3,})(.*)$/);
    if (!m) return null;
    const ch = m[1][0];
    const len = m[1].length;
    const info = m[2];
    if (ch === '`' && info.includes('`')) return null;
    return { ch, len, lang: info };
  }

  function isFenceClose(line, fence) {
    const m = line.match(/^\s*(`{3,}|~{3,})\s*$/);
    return Boolean(m && m[1][0] === fence.ch && m[1].length >= fence.len);
  }

  function parseListLine(line) {
    const u = line.match(/^(\s*)([-*+])\s+(.*)$/);
    if (u) {
      return {
        indent: u[1].replace(/\t/g, '  ').length,
        tag: 'ul',
        text: u[3],
      };
    }
    const o = line.match(/^(\s*)(\d+)\.\s+(.*)$/);
    if (o) {
      return {
        indent: o[1].replace(/\t/g, '  ').length,
        tag: 'ol',
        text: o[3],
      };
    }
    return null;
  }

  function renderListItemContent(tag, text) {
    if (tag === 'ul') {
      const task = text.match(/^\[([ xX])\]\s+(.*)$/);
      if (task) {
        const checked = task[1].toLowerCase() === 'x';
        return {
          isTask: true,
          html: '<input class="task-checkbox" type="checkbox" disabled' +
            (checked ? ' checked' : '') + '> <span>' + formatInline(task[2]) + '</span>',
        };
      }
    }
    return { isTask: false, html: formatInline(text) };
  }

  function parseList(lines, startIdx, minIndent, listTag) {
    let i = startIdx;
    const items = [];
    let baseIndent = minIndent;
    while (i < lines.length) {
      const parsed = parseListLine(lines[i]);
      if (!parsed) break;
      if (parsed.indent < baseIndent) break;
      if (parsed.indent === baseIndent && parsed.tag !== listTag) break;
      if (parsed.indent > baseIndent) {
        if (items.length === 0) {
          baseIndent = parsed.indent;
        } else {
          break;
        }
      }
      const item = renderListItemContent(listTag, parsed.text);
      i++;
      let childHtml = '';
      while (i < lines.length) {
        const next = parseListLine(lines[i]);
        if (!next || next.indent <= baseIndent) break;
        const sub = parseList(lines, i, next.indent, next.tag);
        childHtml += sub.html;
        i = sub.nextIdx;
      }
      items.push('<li' + (item.isTask ? ' class="task-item"' : '') + '>' + item.html + childHtml + '</li>');
    }
    return { html: '<' + listTag + '>' + items.join('') + '</' + listTag + '>', nextIdx: i };
  }

  function matchMathBlockOpen(line) {
    const t = line.trim();
    if (t.startsWith('$$')) {
      const rest = t.slice(2);
      if (rest.endsWith('$$') && rest.length >= 2) {
        return { kind: '$$', singleLine: true, content: rest.slice(0, -2) };
      }
      return { kind: '$$', singleLine: false, content: rest };
    }
    if (t.startsWith('\\[')) {
      const rest = t.slice(2);
      if (rest.endsWith('\\]') && rest.length >= 2) {
        return { kind: '\\[', singleLine: true, content: rest.slice(0, -2) };
      }
      return { kind: '\\[', singleLine: false, content: rest };
    }
    return null;
  }

  function matchMathBlockClose(line, kind) {
    const t = line.trim();
    const closeDelim = kind === '$$' ? '$$' : '\\]';
    if (t === closeDelim) return { closed: true, prefix: '' };
    if (t.endsWith(closeDelim)) {
      return { closed: true, prefix: t.slice(0, -closeDelim.length) };
    }
    return { closed: false, prefix: '' };
  }

  function isBlockStart(lines, i) {
    const line = lines[i];
    if (/^\s*$/.test(line)) return true;
    if (matchFenceOpen(line)) return true;
    if (matchMathBlockOpen(line)) return true;
    if (/^\s*(?:-{3,}|\*{3,}|_{3,})\s*$/.test(line)) return true;
    if (/^(#{1,6})\s+/.test(line)) return true;
    if (line.includes('|') && i + 1 < lines.length && isTableSep(lines[i + 1])) return true;
    if (/^>\s?/.test(line)) return true;
    if (/^\s*[-*+]\s+/.test(line)) return true;
    if (/^\s*\d+\.\s+/.test(line)) return true;
    return false;
  }

  function copyButtonLabel() {
    if (typeof window !== 'undefined' && window.AilaI18n && typeof window.AilaI18n.t === 'function') {
      return escapeHtml(window.AilaI18n.t('copy'));
    }
    return 'Copy';
  }

  function renderCodeBlock(lang, lines, skipHighlight) {
    const cleanLang = (lang || 'text').trim().split(/\s+/)[0] || 'text';
    const rawCode = lines.join('\n');
    const bodyHtml = (skipHighlight && rawCode.length > 3072) ? escapeHtml(rawCode) : highlightCode(rawCode);
    return '<div class="code-block"><div class="code-header"><span>' + escapeHtml(cleanLang) +
      '</span><button class="btn btn-ghost btn-xs copy-code-btn" type="button">' + copyButtonLabel() + '</button></div>' +
      '<pre><code>' + bodyHtml + '</code></pre></div>';
  }

  // Returns character offset inside LF-normalized `text` where all preceding
  // blocks are top-level complete (outside any open fenced code or math block).
  // When `state` ({ scanPos, fence, mathFence, hasContent, lastSafe }) is
  // provided, scanning resumes from `state.scanPos` and persists progress only
  // across complete newline-terminated lines.
  function splitStableBoundary(text, state) {
    if (!text) {
      if (state) {
        state.scanPos = 0;
        state.fence = null;
        state.mathFence = null;
        state.hasContent = false;
        state.lastSafe = 0;
      }
      return 0;
    }
    const len = text.length;
    let pos = state ? (state.scanPos || 0) : 0;
    let fence = state ? (state.fence || null) : null;
    let mathFence = state ? (state.mathFence || null) : null;
    let hasContent = state ? Boolean(state.hasContent) : false;
    let lastSafe = state ? (state.lastSafe || 0) : 0;
    if (pos > len) {
      pos = 0;
      fence = null;
      mathFence = null;
      hasContent = false;
      lastSafe = 0;
    }
    while (pos < len) {
      const nl = text.indexOf('\n', pos);
      if (nl === -1) break;
      const nextPos = nl + 1;
      const line = text.slice(pos, nl);
      if (fence) {
        if (isFenceClose(line, fence)) {
          fence = null;
          hasContent = false;
          lastSafe = nextPos;
        }
      } else if (mathFence) {
        if (matchMathBlockClose(line, mathFence).closed) {
          mathFence = null;
          hasContent = false;
          lastSafe = nextPos;
        }
      } else {
        const open = matchFenceOpen(line);
        if (open) {
          fence = open;
          hasContent = true;
        } else {
          const mathOpen = matchMathBlockOpen(line);
          if (mathOpen) {
            if (mathOpen.singleLine) {
              hasContent = false;
              lastSafe = nextPos;
            } else {
              mathFence = mathOpen.kind;
              hasContent = true;
            }
          } else if (/^\s*$/.test(line)) {
            if (hasContent) {
              lastSafe = nextPos;
              hasContent = false;
            }
          } else {
            hasContent = true;
          }
        }
      }
      pos = nextPos;
    }
    if (state) {
      state.scanPos = pos;
      state.fence = fence;
      state.mathFence = mathFence;
      state.hasContent = hasContent;
      state.lastSafe = lastSafe;
    }
    return lastSafe;
  }

  function renderBlocks(text, opts) {
    const lines = text.replace(/\r\n?/g, '\n').split('\n');
    const out = [];
    let i = 0;

    while (i < lines.length) {
      const line = lines[i];
      const fence = matchFenceOpen(line);
      if (fence) {
        const codeLines = [];
        i++;
        while (i < lines.length && !isFenceClose(lines[i], fence)) {
          codeLines.push(lines[i]);
          i++;
        }
        const closed = (i < lines.length);
        if (closed) i++;
        out.push(renderCodeBlock(fence.lang, codeLines, Boolean(opts && opts.fastTail && !closed)));
        continue;
      }

      if (/^\s*$/.test(line)) { i++; continue; }

      const mathOpen = matchMathBlockOpen(line);
      if (mathOpen) {
        if (mathOpen.singleLine) {
          out.push(renderLatex(mathOpen.content, true));
          i++;
          continue;
        }
        const mathLines = [];
        if (mathOpen.content.trim()) mathLines.push(mathOpen.content);
        i++;
        let closed = false;
        while (i < lines.length) {
          const closeCheck = matchMathBlockClose(lines[i], mathOpen.kind);
          if (closeCheck.closed) {
            if (closeCheck.prefix.trim()) mathLines.push(closeCheck.prefix);
            closed = true;
            i++;
            break;
          }
          mathLines.push(lines[i]);
          i++;
        }
        const tex = mathLines.join('\n').trim();
        if (closed || !opts || !opts.fastTail) {
          out.push(tex ? renderLatex(tex, true) : '');
        } else {
          out.push(wrapMathBlock('<code class="md-math-fallback">' + escapeHtml(tex) + '</code>'));
        }
        continue;
      }

      if (/^\s*(?:-{3,}|\*{3,}|_{3,})\s*$/.test(line)) {
        out.push('<hr>');
        i++;
        continue;
      }

      const heading = line.match(/^(#{1,6})\s+(.*)$/);
      if (heading) {
        const lvl = heading[1].length;
        out.push('<h' + lvl + '>' + formatInline(heading[2]) + '</h' + lvl + '>');
        i++;
        continue;
      }

      if (line.includes('|') && i + 1 < lines.length && isTableSep(lines[i + 1])) {
        const headers = splitTableRow(line);
        const aligns = parseTableAlignments(lines[i + 1]);
        i += 2;
        const rows = [];
        while (
          i < lines.length &&
          lines[i].includes('|') &&
          !/^\s*$/.test(lines[i]) &&
          !matchFenceOpen(lines[i]) &&
          !/^(#{1,6})\s+/.test(lines[i]) &&
          !/^>\s?/.test(lines[i])
        ) {
          rows.push(splitTableRow(lines[i]));
          i++;
        }
        const alignAttr = (idx) => (aligns[idx] ? ' style="text-align:' + aligns[idx] + '"' : '');
        let tbl = '<div class="md-table-wrap"><table><thead><tr>' +
          headers.map((h, idx) => '<th' + alignAttr(idx) + '>' + formatInline(h) + '</th>').join('') +
          '</tr></thead><tbody>';
        for (const r of rows) {
          tbl += '<tr>' +
            headers.map((_, idx) => '<td' + alignAttr(idx) + '>' + formatInline(r[idx] !== undefined ? r[idx] : '') + '</td>').join('') +
            '</tr>';
        }
        tbl += '</tbody></table></div>';
        out.push(tbl);
        continue;
      }

      if (/^>\s?/.test(line)) {
        const q = [];
        while (i < lines.length && /^>\s?/.test(lines[i])) {
          q.push(lines[i].replace(/^>\s?/, ''));
          i++;
        }
        out.push('<blockquote>' + q.map(formatInline).join('<br>') + '</blockquote>');
        continue;
      }

      const listHead = parseListLine(line);
      if (listHead) {
        const listRes = parseList(lines, i, listHead.indent, listHead.tag);
        out.push(listRes.html);
        i = listRes.nextIdx;
        continue;
      }

      const para = [];
      while (i < lines.length && !isBlockStart(lines, i)) {
        para.push(lines[i]);
        i++;
      }
      if (!para.length) {
        para.push(lines[i]);
        i++;
      }
      out.push('<p>' + para.map(formatInline).join('<br>') + '</p>');
    }

    return out.join('');
  }

  const RENDER_CACHE_MAX = 256;
  const renderCache = new Map();

  function renderCached(text) {
    if (!text) return '';
    const raw = String(text);
    const katexReady = (typeof window !== 'undefined' && window.katex && typeof window.katex.renderToString === 'function') ? '1' : '0';
    const mathLabel = mathBlockLabel();
    const copyLabel = copyButtonLabel();
    const key = katexReady + ':' + mathLabel.length + ':' + mathLabel + ':' + copyLabel.length + ':' + copyLabel + ':' + raw;
    const cached = renderCache.get(key);
    if (cached !== undefined) {
      renderCache.delete(key);
      renderCache.set(key, cached);
      return cached;
    }
    const html = '<div class="md-body">' + renderBlocks(raw) + '</div>';
    if (renderCache.size >= RENDER_CACHE_MAX) {
      const oldestKey = renderCache.keys().next().value;
      if (oldestKey !== undefined) renderCache.delete(oldestKey);
    }
    renderCache.set(key, html);
    return html;
  }

  window.AilaMarkdown = {
    escapeHtml,
    highlightCode,
    splitStableBoundary,
    ensureKatexLoaded,
    hydratePendingMath,
    renderBlocksHtml: (text, opts) => (text ? renderBlocks(text, opts) : ''),
    render: renderCached,
  };
})();
