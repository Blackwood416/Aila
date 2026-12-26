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

  function formatInline(raw) {
    const codeSpans = [];
    const escapes = [];
    let built = '';
    let i = 0;
    while (i < raw.length) {
      const ch = raw[i];
      if (ch === '\\' && i + 1 < raw.length && /[\\`*_{}[\]()#+\-.!|>~]/.test(raw[i + 1])) {
        const idx = escapes.length;
        escapes.push(escapeHtml(raw[i + 1]));
        built += '\x00E' + idx + '\x00';
        i += 2;
        continue;
      }
      if (ch === '`') {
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
          built += '\x00C' + idx + '\x00';
          i = found + len;
          continue;
        }
        built += raw.slice(i, i + len);
        i += len;
        continue;
      }
      built += ch;
      i++;
    }

    let s = escapeHtml(built);
    s = s.replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, (full, label, href) => {
      const resolvedHref = href
        .replace(/\x00E(\d+)\x00/g, (_, idx) => escapes[Number(idx)])
        .replace(/&amp;/g, '&');
      const clean = safeUrl(resolvedHref);
      if (!clean) return label;
      return '<a href="' + escapeHtml(clean) + '" target="_blank" rel="noopener noreferrer">' + label + '</a>';
    });
    s = s.replace(/\*\*\*((?:[^*\n]|\*(?!\*\*))+?)\*\*\*/g, '<strong><em>$1</em></strong>');
    s = s.replace(/___((?:[^_\n]|_(?!__))+?)___/g, '<strong><em>$1</em></strong>');
    s = s.replace(/\*\*((?:[^*\n]|\*(?!\*))+?)\*\*/g, '<strong>$1</strong>');
    s = s.replace(/__((?:[^_\n]|_(?!_))+?)__/g, '<strong>$1</strong>');
    s = s.replace(/~~([^~\n]+)~~/g, '<del>$1</del>');
    s = s.replace(/(^|[^\w*])\*([^*\n]+)\*(?!\w)/g, '$1<em>$2</em>');
    s = s.replace(/(^|[^\w_])_([^_\n]+)_(?!\w)/g, '$1<em>$2</em>');
    s = s.replace(/\x00E(\d+)\x00/g, (_, idx) => escapes[Number(idx)]);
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

  function isBlockStart(lines, i) {
    const line = lines[i];
    if (/^\s*$/.test(line)) return true;
    if (matchFenceOpen(line)) return true;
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
  // blocks are top-level complete (outside any open fenced code block).
  // When `state` ({ scanPos, fence, hasContent, lastSafe }) is provided,
  // scanning resumes from `state.scanPos` and persists progress only across
  // complete newline-terminated lines.
  function splitStableBoundary(text, state) {
    if (!text) {
      if (state) {
        state.scanPos = 0;
        state.fence = null;
        state.hasContent = false;
        state.lastSafe = 0;
      }
      return 0;
    }
    const len = text.length;
    let pos = state ? (state.scanPos || 0) : 0;
    let fence = state ? (state.fence || null) : null;
    let hasContent = state ? Boolean(state.hasContent) : false;
    let lastSafe = state ? (state.lastSafe || 0) : 0;
    if (pos > len) {
      pos = 0;
      fence = null;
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
      } else {
        const open = matchFenceOpen(line);
        if (open) {
          fence = open;
          hasContent = true;
        } else if (/^\s*$/.test(line)) {
          if (hasContent) {
            lastSafe = nextPos;
            hasContent = false;
          }
        } else {
          hasContent = true;
        }
      }
      pos = nextPos;
    }
    if (state) {
      state.scanPos = pos;
      state.fence = fence;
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

  window.AilaMarkdown = {
    escapeHtml,
    highlightCode,
    splitStableBoundary,
    renderBlocksHtml: (text, opts) => (text ? renderBlocks(text, opts) : ''),
    render: (text) => (text ? '<div class="md-body">' + renderBlocks(text) + '</div>' : ''),
  };
})();
