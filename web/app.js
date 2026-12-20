const PRESET_QUESTIONS = [
  "中芯国际2025年的营业收入和归属于上市公司股东的净利润分别是多少？同比变化如何？",
  "寒武纪2025年的研发投入合计、占营业收入比例以及研发人员数量分别是多少？",
  "北方华创2025年前五名客户销售额及占年度销售总额的比例是多少？",
  "对比北方华创、中微公司、拓荆科技三家半导体设备公司2025年的营业收入和研发投入占营收比例。",
  "在已入库的12家半导体公司中，哪些公司的研发投入占营业收入比例最高？请列出数值并排序。",
  "在12家公司中，哪些公司2025年归母净利润出现亏损或同比大幅下滑？主要原因是什么？",
];

const els = {
  statusPills: document.getElementById("statusPills"),
  companyFilter: document.getElementById("companyFilter"),
  retrievalMode: document.getElementById("retrievalMode"),
  topK: document.getElementById("topK"),
  panoramicBalance: document.getElementById("panoramicBalance"),
  questionInput: document.getElementById("questionInput"),
  askBtn: document.getElementById("askBtn"),
  presetChips: document.getElementById("presetChips"),
  emptyState: document.getElementById("emptyState"),
  companyGrid: document.getElementById("companyGrid"),
  loadingState: document.getElementById("loadingState"),
  answerContent: document.getElementById("answerContent"),
  answerMeta: document.getElementById("answerMeta"),
  answerQuestion: document.getElementById("answerQuestion"),
  answerBody: document.getElementById("answerBody"),
  citationSummary: document.getElementById("citationSummary"),
  evidenceSub: document.getElementById("evidenceSub"),
  evidenceCount: document.getElementById("evidenceCount"),
  evidenceList: document.getElementById("evidenceList"),
};

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function renderInline(text) {
  let html = escapeHtml(text);
  // 粗体与行内代码
  html = html.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  html = html.replace(/`([^`]+)`/g, "<code>$1</code>");
  // 将 [1] 或 [1][2] 或 [1, 2] 转为可点击出处按钮
  html = html.replace(/\[(\d+(?:\s*[,，]\s*\d+)*)\]/g, (_, nums) => {
    return nums
      .split(/[,，]/)
      .map((n) => {
        const id = n.trim();
        return `<button type="button" class="cite-ref" data-cite="${id}" title="定位到证据 [${id}]">${id}</button>`;
      })
      .join("");
  });
  return html;
}

function parseMarkdownTable(lines, startIdx) {
  const tableLines = [];
  let i = startIdx;
  while (i < lines.length && lines[i].trim().startsWith("|")) {
    tableLines.push(lines[i].trim());
    i++;
  }
  if (tableLines.length < 2) return null;

  const parseRow = (line) =>
    line
      .replace(/^\|/, "")
      .replace(/\|$/, "")
      .split("|")
      .map((c) => c.trim());

  const headers = parseRow(tableLines[0]);
  const sepLine = tableLines[1];
  const isSep = /^\|?[\s:-]+\|[\s|:-]+$/.test(sepLine);
  const bodyStart = isSep ? 2 : 1;

  let html = '<div class="table-scroll"><table><thead><tr>';
  headers.forEach((h) => {
    html += `<th>${renderInline(h)}</th>`;
  });
  html += "</tr></thead><tbody>";

  for (let r = bodyStart; r < tableLines.length; r++) {
    const cells = parseRow(tableLines[r]);
    html += "<tr>";
    for (let c = 0; c < headers.length; c++) {
      html += `<td>${renderInline(cells[c] || "")}</td>`;
    }
    html += "</tr>";
  }
  html += "</tbody></table></div>";
  return { html, nextIdx: i };
}

function renderMarkdown(md) {
  const lines = String(md || "").replace(/\r\n/g, "\n").split("\n");
  let html = "";
  let i = 0;
  let inUl = false;
  let inOl = false;

  const closeLists = () => {
    if (inUl) { html += "</ul>"; inUl = false; }
    if (inOl) { html += "</ol>"; inOl = false; }
  };

  while (i < lines.length) {
    const line = lines[i];
    const trimmed = line.trim();

    if (!trimmed) {
      closeLists();
      i++;
      continue;
    }

    // Markdown 表格
    if (trimmed.startsWith("|") && i + 1 < lines.length && lines[i + 1].trim().startsWith("|")) {
      closeLists();
      const tbl = parseMarkdownTable(lines, i);
      if (tbl) {
        html += tbl.html;
        i = tbl.nextIdx;
        continue;
      }
    }

    // 标题
    const hMatch = trimmed.match(/^(#{1,4})\s+(.*)$/);
    if (hMatch) {
      closeLists();
      const level = Math.min(4, Math.max(2, hMatch[1].length + 1));
      html += `<h${level}>${renderInline(hMatch[2])}</h${level}>`;
      i++;
      continue;
    }

    // 无序列表
    const ulMatch = trimmed.match(/^[-*•]\s+(.*)$/);
    if (ulMatch) {
      if (inOl) { html += "</ol>"; inOl = false; }
      if (!inUl) { html += "<ul>"; inUl = true; }
      html += `<li>${renderInline(ulMatch[1])}</li>`;
      i++;
      continue;
    }

    // 有序列表
    const olMatch = trimmed.match(/^\d+\.\s+(.*)$/);
    if (olMatch) {
      if (inUl) { html += "</ul>"; inUl = false; }
      if (!inOl) { html += "<ol>"; inOl = true; }
      html += `<li>${renderInline(olMatch[1])}</li>`;
      i++;
      continue;
    }

    closeLists();
    html += `<p>${renderInline(trimmed)}</p>`;
    i++;
  }
  closeLists();
  return html;
}

function renderEvidenceChunkBody(cit) {
  if (cit.chunk_type !== "table") {
    return `<div class="ev-body">${escapeHtml(cit.text)}</div>`;
  }
  const lines = cit.text.split("\n");
  const tableStart = lines.findIndex((ln) => ln.trim().startsWith("|"));
  if (tableStart === -1) {
    return `<div class="ev-body">${escapeHtml(cit.text)}</div>`;
  }
  const captionLines = lines.slice(0, tableStart).filter((ln) => ln.trim());
  const captionHtml = captionLines.length
    ? `<div class="ev-caption">${escapeHtml(captionLines.join(" · "))}</div>`
    : "";
  const parsed = parseMarkdownTable(lines, tableStart);
  if (!parsed) {
    return `<div class="ev-body">${escapeHtml(cit.text)}</div>`;
  }
  return `<div class="ev-body table-body">${captionHtml}${parsed.html}</div>`;
}

function highlightEvidence(citeId) {
  document.querySelectorAll(".evidence-card.highlight").forEach((el) => {
    el.classList.remove("highlight");
  });
  const card = document.getElementById(`evidence-${citeId}`);
  if (card) {
    card.classList.add("highlight");
    card.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }
}

function renderResult(data) {
  els.emptyState.classList.add("hidden");
  els.loadingState.classList.add("hidden");
  els.answerContent.classList.remove("hidden");

  const modeLabels = {
    hybrid: "混合检索 (Vector + BM25)",
    vector: "仅向量检索",
    bm25: "仅 BM25 检索",
  };
  const ret = data.retrieval || {};
  const lat = data.latency || {};

  els.answerMeta.innerHTML = `
    <span class="meta-tag meta-tag-primary">${modeLabels[ret.mode] || ret.mode}</span>
    <span class="meta-tag">路由策略：${escapeHtml(ret.strategy || "global")}</span>
    <span class="meta-tag">召回 ${ret.num_chunks || 0} 块</span>
    <span class="meta-tag">检索 ${lat.retrieval_sec ?? "-"}s · 生成 ${lat.llm_sec ?? "-"}s</span>
    <span class="meta-tag">模型：${escapeHtml(data.model || "")}</span>
  `;
  els.answerQuestion.textContent = data.question;
  els.answerBody.innerHTML = renderMarkdown(data.answer);

  // 答案下方出处总览条
  const citations = data.citations || [];
  if (citations.length) {
    els.citationSummary.innerHTML = `
      <div class="citation-summary-title">本次回答参考的财报出处（点击右侧高亮定位）：</div>
      <div class="citation-pills">
        ${citations
          .map(
            (c) => `
          <button type="button" class="citation-pill" data-cite="${c.id}">
            [${c.id}] ${escapeHtml(c.company)} · P.${c.page} · ${c.chunk_type === "table" ? "表格" : "正文"}
          </button>`
          )
          .join("")}
      </div>
    `;
  } else {
    els.citationSummary.innerHTML = "";
  }

  // 右侧完整证据卡片
  els.evidenceCount.textContent = `${citations.length} 条`;
  els.evidenceSub.textContent = `按 ${modeLabels[ret.mode] || ret.mode} 排序，点击左侧 [编号] 可直接高亮对应原文`;
  els.evidenceList.innerHTML = citations
    .map((c) => {
      const typeBadge =
        c.chunk_type === "table"
          ? '<span class="ev-type-table">还原表格</span>'
          : '<span class="ev-type-text">正文片段</span>';
      return `
        <article class="evidence-card" id="evidence-${c.id}">
          <div class="ev-top">
            <div class="ev-title-group">
              <span class="ev-num">[${c.id}]</span>
              <span class="ev-company">${escapeHtml(c.company)} (${escapeHtml(c.stock_code)})</span>
              ${typeBadge}
            </div>
            <span class="ev-page">第 ${c.page} 页</span>
          </div>
          <div class="ev-chapter">${escapeHtml(c.year)}年年报 · ${escapeHtml(c.chapter)}</div>
          <div class="ev-scores">
            <span>综合: ${c.final_score}</span>
            <span>向量: ${c.vector_score} (#${c.vector_rank})</span>
            <span>BM25: ${c.bm25_score} (#${c.bm25_rank})</span>
          </div>
          ${renderEvidenceChunkBody(c)}
        </article>
      `;
    })
    .join("");

  // 绑定点击溯源高亮
  document.querySelectorAll("[data-cite]").forEach((btn) => {
    btn.addEventListener("click", () => highlightEvidence(btn.dataset.cite));
  });
}

async function askQuestion() {
  const question = els.questionInput.value.trim();
  if (!question) return;

  els.askBtn.disabled = true;
  els.emptyState.classList.add("hidden");
  els.answerContent.classList.add("hidden");
  els.loadingState.classList.remove("hidden");

  try {
    const resp = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        top_k: Number(els.topK.value),
        mode: els.retrievalMode.value,
        company_filter: els.companyFilter.value || null,
        panoramic_balance: els.panoramicBalance.checked,
      }),
    });
    if (!resp.ok) {
      const errData = await resp.json().catch(() => ({}));
      throw new Error(errData.detail || `HTTP ${resp.status}`);
    }
    const data = await resp.json();
    renderResult(data);
  } catch (err) {
    els.loadingState.classList.add("hidden");
    els.answerContent.classList.remove("hidden");
    els.answerMeta.innerHTML = '<span class="meta-tag" style="color:#b91c1c;background:#fef2f2;border-color:#fecaca;">请求出错</span>';
    els.answerQuestion.textContent = question;
    els.answerBody.innerHTML = `<p style="color:#b91c1c;">${escapeHtml(err.message)}</p>`;
    els.citationSummary.innerHTML = "";
  } finally {
    els.askBtn.disabled = false;
  }
}

async function loadStats() {
  try {
    const resp = await fetch("/api/stats");
    const data = await resp.json();
    const ps = data.parse_stats || {};
    const companies = data.companies || [];
    const ollama = data.ollama || {};

    els.statusPills.innerHTML = `
      <span class="pill">${companies.length} 家半导体公司</span>
      <span class="pill">${(ps.total_pages || 0).toLocaleString()} 页年报</span>
      <span class="pill">${(ps.total_chunks || 0).toLocaleString()} 切块（表格 ${(ps.total_table_chunks || 0).toLocaleString()}）</span>
      <span class="pill ${ollama.ok ? "pill-ok" : "pill-err"}">
        Ollama ${ollama.ok ? `在线 · ${escapeHtml(ollama.active_model)}` : "离线"}
      </span>
    `;

    // 填充公司下拉框和主页公司卡片
    companies.forEach((c) => {
      const opt = document.createElement("option");
      opt.value = c.name;
      opt.textContent = `${c.name} (${c.code}) · ${c.subsector || ""}`;
      els.companyFilter.appendChild(opt);
    });

    els.companyGrid.innerHTML = companies
      .map(
        (c) => `
        <div class="company-chip" data-company="${escapeHtml(c.name)}">
          <div class="c-name">${escapeHtml(c.name)}</div>
          <div class="c-meta">${escapeHtml(c.code)} · ${escapeHtml(c.subsector || "")}</div>
        </div>`
      )
      .join("");

    els.companyGrid.querySelectorAll(".company-chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        const name = chip.dataset.company;
        els.questionInput.value = `${name}2025年的营业收入、归属于上市公司股东的净利润以及研发投入占营收比例分别是多少？`;
        els.questionInput.focus();
      });
    });
  } catch (err) {
    els.statusPills.innerHTML = `<span class="pill pill-err">无法连接后端服务</span>`;
  }
}

function initPresets() {
  els.presetChips.innerHTML = PRESET_QUESTIONS.map(
    (q) => `<button type="button" class="preset-chip">${escapeHtml(q)}</button>`
  ).join("");
  els.presetChips.querySelectorAll(".preset-chip").forEach((btn, idx) => {
    btn.addEventListener("click", () => {
      els.questionInput.value = PRESET_QUESTIONS[idx];
      askQuestion();
    });
  });
}

els.askBtn.addEventListener("click", askQuestion);
els.questionInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
    e.preventDefault();
    askQuestion();
  }
});

initPresets();
loadStats();
