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
    let s = escapeHtml(raw).replace(/`([^`\n]+)`/g, (_, code) => {
      const idx = codeSpans.length;
      codeSpans.push('<code>' + code + '</code>');
      return '\x00C' + idx + '\x00';
    });
    s = s.replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, (full, label, href) => {
      const clean = safeUrl(href.replace(/&amp;/g, '&'));
      if (!clean) return label;
      return '<a href="' + escapeHtml(clean) + '" target="_blank" rel="noopener noreferrer">' + label + '</a>';
    });
    s = s.replace(/\*\*([^*\n]+)\*\*/g, '<strong>$1</strong>');
    s = s.replace(/__([^_\n]+)__/g, '<strong>$1</strong>');
    s = s.replace(/~~([^~\n]+)~~/g, '<del>$1</del>');
    s = s.replace(/(^|[^\w*])\*([^*\n]+)\*(?!\w)/g, '$1<em>$2</em>');
    s = s.replace(/(^|[^\w_])_([^_\n]+)_(?!\w)/g, '$1<em>$2</em>');
    return s.replace(/\x00C(\d+)\x00/g, (_, idx) => codeSpans[Number(idx)]);
  }

  function splitTableRow(line) {
    const trimmed = line.trim().replace(/^\|/, '').replace(/\|$/, '');
    return trimmed.split('|').map((c) => c.trim());
  }

  function isTableSep(line) {
    return /^\s*\|?(\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$/.test(line) ||
      /^\s*\|?\s*:?-{3,}:?\s*\|?\s*$/.test(line) && line.includes('|');
  }

  function renderCodeBlock(lang, lines) {
    const cleanLang = (lang || 'text').trim().split(/\s+/)[0] || 'text';
    const rawCode = lines.join('\n');
    return '<div class="code-block"><div class="code-header"><span>' + escapeHtml(cleanLang) +
      '</span><button class="btn btn-ghost btn-xs copy-code-btn" type="button">Copy</button></div>' +
      '<pre><code>' + highlightCode(rawCode) + '</code></pre></div>';
  }

  function renderBlocks(text) {
    const lines = text.replace(/\r\n?/g, '\n').split('\n');
    const out = [];
    let i = 0;

    while (i < lines.length) {
      const line = lines[i];
      const fence = line.match(/^```(.*)$/);
      if (fence) {
        const lang = fence[1];
        const codeLines = [];
        i++;
        while (i < lines.length && !/^```\s*$/.test(lines[i])) {
          codeLines.push(lines[i]);
          i++;
        }
        if (i < lines.length) i++;
        out.push(renderCodeBlock(lang, codeLines));
        continue;
      }

      if (/^\s*$/.test(line)) { i++; continue; }

      if (/^\s*(?:-{3,}|\*{3,})\s*$/.test(line)) {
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
        i += 2;
        const rows = [];
        while (i < lines.length && lines[i].includes('|') && !/^\s*$/.test(lines[i])) {
          rows.push(splitTableRow(lines[i]));
          i++;
        }
        let tbl = '<table><thead><tr>' + headers.map((h) => '<th>' + formatInline(h) + '</th>').join('') + '</tr></thead><tbody>';
        for (const r of rows) {
          tbl += '<tr>' + headers.map((_, idx) => '<td>' + formatInline(r[idx] || '') + '</td>').join('') + '</tr>';
        }
        tbl += '</tbody></table>';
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

      if (/^\s*[-*]\s+/.test(line)) {
        const items = [];
        while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) {
          items.push('<li>' + formatInline(lines[i].replace(/^\s*[-*]\s+/, '')) + '</li>');
          i++;
        }
        out.push('<ul>' + items.join('') + '</ul>');
        continue;
      }

      if (/^\s*\d+\.\s+/.test(line)) {
        const items = [];
        while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
          items.push('<li>' + formatInline(lines[i].replace(/^\s*\d+\.\s+/, '')) + '</li>');
          i++;
        }
        out.push('<ol>' + items.join('') + '</ol>');
        continue;
      }

      const para = [];
      while (
        i < lines.length &&
        !/^\s*$/.test(lines[i]) &&
        !/^```/.test(lines[i]) &&
        !/^(#{1,6})\s+/.test(lines[i]) &&
        !/^>\s?/.test(lines[i]) &&
        !/^\s*[-*]\s+/.test(lines[i]) &&
        !/^\s*\d+\.\s+/.test(lines[i]) &&
        !/^\s*(?:-{3,}|\*{3,})\s*$/.test(lines[i])
      ) {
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
    render: (text) => (text ? '<div class="md-body">' + renderBlocks(text) + '</div>' : ''),
  };
})();
