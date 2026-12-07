(() => {
  const $ = (id) => document.getElementById(id);
  const { TransportCanvas, unbalancedSinkhornKL } = window.AnalogyCanvas;

  let pgCanvas = null;
  let aCanvas = null;
  let presets = {};
  let activePresetId = 'rag_backpressure';
  let lastPg = null;
  let lastA = null;
  let lastASweep = null;
  let lastB = null;
  let lastBSweep = null;
  let traceIdx = 0;
  let traceTimer = null;

  // Tab switching
  function switchTab(tab) {
    document.querySelectorAll('.tab-btn').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.tab === tab)));
    document.querySelectorAll('.tab-panel').forEach((p) => { p.hidden = p.id !== `tab-${tab}`; });
  }
  document.querySelectorAll('.tab-btn').forEach((btn) => {
    btn.addEventListener('click', () => switchTab(btn.dataset.tab));
  });

  async function api(url, opts = {}) {
    const r = await fetch(url, { headers: { 'Content-Type': 'application/json' }, ...opts });
    const j = await r.json();
    if (!r.ok) throw new Error(j.error || `HTTP ${r.status}`);
    return j;
  }

  // ==================== DARK SVG CURVE RENDERER ====================
  function renderCurveSVG(svg, legendEl, rows, xKey, yKey, groupKey, xVals) {
    const colors = {
      analogy_graph: '#10b981',
      ablation_no_uot: '#f59e0b',
      ablation_no_hubs: '#38bdf8',
      vector_sim: '#f43f5e',
      random_bfs: '#94a3b8',
      exact_solver: '#a78bfa',
      random_monkey: '#94a3b8',
      vanilla_llm: '#f59e0b',
      vector_rag: '#f43f5e',
      shakespeare_rouge_l: '#f43f5e',
      side_effect_pass: '#10b981',
    };
    const groups = [...new Set(rows.map((r) => r[groupKey]))];
    const W = 460, H = 190, padL = 40, padR = 16, padT = 14, padB = 26;
    let html = '';
    [0.0, 0.5, 1.0].forEach((yv) => {
      const y = (H - padB) - yv * (H - padT - padB);
      html += `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="rgba(148,163,184,0.14)" stroke-dasharray="3 3" stroke-width="1"/>`;
      html += `<text x="${padL - 6}" y="${(y + 4).toFixed(1)}" text-anchor="end" font-size="12" fill="#b6c4d9">${yv.toFixed(1)}</text>`;
    });
    html += `<line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="#475569" stroke-width="1.2"/>`;
    html += `<line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="#475569" stroke-width="1.2"/>`;

    xVals.forEach((xv, i) => {
      const x = padL + (i / Math.max(1, xVals.length - 1)) * (W - padL - padR);
      html += `<text x="${x}" y="${H - 8}" text-anchor="middle" font-size="12" fill="#b6c4d9">${xv}</text>`;
    });

    let legHtml = '';
    groups.forEach((g) => {
      const col = colors[g] || '#e2e8f0';
      const coords = xVals.map((xv, i) => {
        const match = rows.filter((r) => r[groupKey] === g && r[xKey] === xv);
        const val = match.length ? match.reduce((s, r) => s + Number(r[yKey] || 0), 0) / match.length : 0;
        const x = padL + (i / Math.max(1, xVals.length - 1)) * (W - padL - padR);
        const y = (H - padB) - Math.min(1, Math.max(0, val)) * (H - padT - padB);
        return { x, y };
      });
      const pts = coords.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(' ');
      html += `<polyline fill="none" stroke="${col}" stroke-width="2.2" points="${pts}"/>`;
      coords.forEach((p) => {
        html += `<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="3" fill="${col}"/>`;
      });
      legHtml += `<span style="color:${col}"><i style="background:${col}"></i>${g}</span>`;
    });
    svg.innerHTML = html;
    if (legendEl) legendEl.innerHTML = legHtml;
  }

  // ==================== TAB 1: PLAYGROUND ====================
  function renderPlayground(res) {
    lastPg = res;
    const items = res.items || [];
    const keptN = items.filter((it) => it.kept).length;
    const prunedN = items.length - keptN;
    $('pg-kpi-saved').textContent = `${res.tokens_saved_pct}%`;
    $('pg-kpi-tok').textContent = `${res.tokens_before} -> ${res.tokens_after} tokens`;
    $('pg-kpi-kept').textContent = `${keptN} / ${prunedN}`;
    $('pg-kpi-conf').textContent = (res.dual_confidence ?? 0).toFixed(3);
    $('pg-kpi-rho').textContent = Number(res.rho).toFixed(2);
    $('pg-kpi-regime').textContent = res.rho < 0.6 ? 'Strict KL-UOT Pruning' : res.rho < 2.0 ? 'Intermediate Slack' : 'Balanced OT (Forced Match)';

    $('pg-chunks-list').innerHTML = items.map((it) => `
      <div class="chunk-item ${it.kept ? 'kept' : 'pruned'}">
        <div class="row" style="justify-content:space-between;margin-bottom:3px;">
          <span class="mono" style="font-size:13px;color:${it.kept ? 'var(--ok)' : 'var(--rose)'};">
            ${it.kept ? 'KEEP' : 'PRUNE'} · ret=${it.ot_retention.toFixed(3)} · mech=${it.mech_sim.toFixed(2)}
          </span>
          <span class="muted">${it.tokens} tok</span>
        </div>
        <div style="font-size:14px;">${it.text}</div>
      </div>
    `).join('');

    if (pgCanvas) {
      pgCanvas.setData({
        sourceLabel: 'QUERY',
        sourceSub: `rho=${Number(res.rho).toFixed(2)}`,
        nodes: items.map((it, idx) => ({
          id: `chunk_${idx}`,
          label: `Chunk #${idx + 1} (${it.tokens} tok)`,
          sub: `${it.kept ? 'KEEP' : 'PRUNE'} ret=${it.ot_retention.toFixed(2)}`,
          status: it.kept ? 'accept' : 'prune',
          retention: it.ot_retention,
        })),
      });
    }
  }

  async function runPlayground() {
    const query = $('pg-query-in').value.trim();
    const chunks = $('pg-chunks-in').value.split('\n').map((s) => s.trim()).filter(Boolean);
    const rho = Number($('pg-rho').value);
    const res = await api('/api/playground/prune', {
      method: 'POST',
      body: JSON.stringify({ query, chunks, rho, eps: 0.06, min_retention: 0.24 }),
    });
    renderPlayground(res);
  }

  // 60fps client-side KL-UOT phase-transition when dragging rho slider
  $('pg-rho').addEventListener('input', () => {
    const rho = Number($('pg-rho').value);
    $('pg-rho-val').textContent = rho.toFixed(2);
    if (!lastPg || !lastPg.cost_matrix) return;
    const { retentions } = unbalancedSinkhornKL(lastPg.cost_matrix, 0.06, rho, Math.max(0.25, rho * 1.35));
    let tokAfter = 0;
    const updatedItems = lastPg.items.map((it, i) => {
      const ret = retentions[i] ?? it.ot_retention;
      const kept = ret >= 0.24;
      if (kept) tokAfter += it.tokens;
      return { ...it, ot_retention: Number(ret.toFixed(4)), kept };
    });
    const savedPct = Number((100 * (lastPg.tokens_before - tokAfter) / Math.max(1, lastPg.tokens_before)).toFixed(1));
    renderPlayground({
      ...lastPg,
      rho,
      tokens_after: tokAfter,
      tokens_saved_pct: savedPct,
      items: updatedItems,
    });
  });

  $('btn-pg-run').addEventListener('click', runPlayground);
  $('btn-pg-toggle-edit').addEventListener('click', () => { $('pg-editor').hidden = !$('pg-editor').hidden; });
  $('btn-pg-copy').addEventListener('click', () => {
    navigator.clipboard?.writeText($('pg-sdk-code').textContent);
    $('btn-pg-copy').textContent = 'COPIED';
    setTimeout(() => { $('btn-pg-copy').textContent = 'COPY'; }, 1200);
  });

  // ==================== TAB 2: PILLAR A ====================
  function renderPillarACanvas(data, stepLimit) {
    if (!aCanvas || !data) return;
    const sol = $('a-trace-solver').value;
    const run = data.runs[sol] || data.runs.analogy_graph;
    const trace = run?.trace || [];
    const active = trace.slice(0, stepLimit);
    const byCid = {};
    active.forEach((st) => { byCid[st.candidate_id] = st; });
    aCanvas.setData({
      sourceLabel: data.family,
      sourceSub: data.split,
      nodes: (data.candidate_subgraphs || []).map((c) => {
        const st = byCid[c.candidate_id];
        return {
          id: c.candidate_id,
          label: `${c.candidate_id} (${c.domain})`,
          sub: st ? `${st.action.toUpperCase()} ret=${st.ot_retention ?? '-'}` : 'pending',
          status: st ? st.action : 'idle',
          retention: st?.ot_retention ?? 0.5,
        };
      }),
    });
    const cur = active[active.length - 1];
    $('a-trace-step-label').textContent = `Step ${active.length} / ${trace.length}`;
    $('a-trace-reason').textContent = cur ? `${cur.candidate_id}: ${cur.action} (${cur.reason})` : 'Ready';
  }

  async function runPillarA() {
    const data = await api('/api/pillar-a/run', {
      method: 'POST',
      body: JSON.stringify({
        family: $('a-family').value,
        split: $('a-split').value,
        seed: Number($('a-seed').value),
        budget: Number($('a-budget').value),
        n_decoys: Number($('a-decoys').value),
      }),
    });
    lastA = data;
    const ag = data.runs.analogy_graph?.verification || {};
    const vec = data.runs.vector_sim?.verification || {};
    $('kpi-a-succ').textContent = ag.success_at_budget ? 'PASS' : 'FAIL';
    $('kpi-a-succ-sub').textContent = `Budget ${ag.budget_used}/${data.budget} (${data.split})`;
    $('kpi-a-far').textContent = (ag.false_adoption_rate ?? 0).toFixed(2);
    $('kpi-a-vec').textContent = vec.success_at_budget ? 'PASS' : 'FAIL';
    $('kpi-a-cost').textContent = ag.first_valid_cost ?? '--';

    let tbl = '<table class="data"><thead><tr><th>Solver</th><th>Success</th><th>FAR</th><th>Cost</th><th>ms</th></tr></thead><tbody>';
    for (const [slv, r] of Object.entries(data.runs)) {
      const v = r.verification;
      tbl += `<tr><td><strong>${slv}</strong></td><td><span class="badge ${v.success_at_budget ? 'ok' : 'rose'}">${v.success_at_budget ? 'PASS' : 'FAIL'}</span></td><td>${(v.false_adoption_rate ?? 0).toFixed(2)}</td><td>${v.first_valid_cost ?? '-'}</td><td>${r.elapsed_ms}</td></tr>`;
    }
    tbl += '</tbody></table>';
    $('a-table-wrap').innerHTML = tbl;

    const sol = $('a-trace-solver').value;
    traceIdx = (data.runs[sol]?.trace || []).length;
    renderPillarACanvas(data, traceIdx);
    if (lastASweep) {
      const famRows = lastASweep.summary.filter((r) => r.family === $('a-family').value);
      renderCurveSVG($('a-curve-svg'), $('a-curve-legend'), famRows, 'budget', 'success_rate', 'solver', lastASweep.budgets || [4, 8, 16, 32]);
    }
  }

  $('btn-a-run').addEventListener('click', runPillarA);
  $('btn-a-sweep').addEventListener('click', async () => {
    const data = await api('/api/pillar-a/sweep', {
      method: 'POST',
      body: JSON.stringify({ families: [$('a-family').value], seeds: [101, 102, 103, 104, 105], budgets: [4, 8, 16, 32], split: $('a-split').value }),
    });
    lastASweep = data;
    renderCurveSVG($('a-curve-svg'), $('a-curve-legend'), data.summary, 'budget', 'success_rate', 'solver', [4, 8, 16, 32]);
  });
  $('a-trace-solver').addEventListener('change', () => {
    if (!lastA) return;
    const sol = $('a-trace-solver').value;
    traceIdx = (lastA.runs[sol]?.trace || []).length;
    renderPillarACanvas(lastA, traceIdx);
  });
  $('btn-a-step').addEventListener('click', () => {
    if (!lastA) return;
    const sol = $('a-trace-solver').value;
    const maxLen = Math.max(1, (lastA.runs[sol]?.trace || []).length);
    traceIdx = (traceIdx % maxLen) + 1;
    renderPillarACanvas(lastA, traceIdx);
  });
  $('btn-a-play').addEventListener('click', () => {
    if (!lastA) return;
    if (traceTimer) { clearInterval(traceTimer); traceTimer = null; $('btn-a-play').textContent = 'PLAY'; return; }
    traceIdx = 0;
    $('btn-a-play').textContent = 'PAUSE';
    const sol = $('a-trace-solver').value;
    const maxLen = Math.max(1, (lastA.runs[sol]?.trace || []).length);
    traceTimer = setInterval(() => {
      traceIdx += 1;
      renderPillarACanvas(lastA, traceIdx);
      if (traceIdx >= maxLen) { clearInterval(traceTimer); traceTimer = null; $('btn-a-play').textContent = 'PLAY'; }
    }, 350);
  });
  $('btn-a-export').addEventListener('click', () => {
    if (!lastA) return;
    const blob = new Blob([JSON.stringify({ run: lastA, sweep: lastASweep }, null, 2)], { type: 'application/json' });
    const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = `${lastA.problem_id}_receipt.json`; a.click();
  });

  // ==================== TAB 3: PILLAR B ====================
  function renderMonkeyOutputs(data, revealDiff) {
    const goldSet = new Set((data.original_text.toLowerCase().match(/[a-z0-9']+/g) || []));
    const noiseSet = new Set((data.pool_tokens || []).filter((w) => !goldSet.has(w.toLowerCase())));
    $('b-outputs').innerHTML = Object.entries(data.runs).map(([cond, r]) => {
      const m = r.metrics;
      let bodyHtml = r.reconstructed_text;
      if (revealDiff) {
        bodyHtml = r.reconstructed_text.split(/(\s+)/).map((part) => {
          const clean = part.toLowerCase().replace(/[^a-z0-9']/g, '');
          if (!clean) return part;
          if (goldSet.has(clean)) return `<span class="tok-gold">${part}</span>`;
          if (noiseSet.has(clean)) return `<span class="tok-noise">${part}</span>`;
          return part;
        }).join('');
      }
      return `<div class="chunk-item ${cond === 'analogy_graph' ? 'kept' : ''}">
        <div class="row" style="justify-content:space-between;margin-bottom:4px;">
          <strong class="mono" style="font-size:13px;color:${cond === 'analogy_graph' ? 'var(--ok)' : 'var(--cyan)'};">${cond}</strong>
          <span class="muted">F1=${m.f1} · Leak=${m.noise_leak_rate}</span>
        </div>
        <div style="font-size:14px;">${bodyHtml}</div>
      </div>`;
    }).join('');
  }

  async function runPillarB() {
    const data = await api('/api/pillar-b/run', {
      method: 'POST',
      body: JSON.stringify({
        text_id: $('b-corpus').value,
        density: Number($('b-density').value),
        coverage: Number($('b-coverage').value),
        noise_mode: 'semantic_decoy',
        llm_mode: $('b-llm-mode').value,
      }),
    });
    lastB = data;
    $('b-confound-badge').innerHTML = data.memorization_confound
      ? '<span class="badge warn">KNOWN LITERARY (MEMORIZED)</span>'
      : '<span class="badge ok">UNSEEN CONTROL (0% PRETRAINING)</span>';
    $('b-pool-tokens').textContent = data.pool_tokens.join(' · ');
    $('b-original-text').textContent = data.original_text;
    $('b-original-box').hidden = true;
    $('btn-b-reveal').textContent = 'REVEAL ORIGINAL TEXT';

    const ag = data.runs.analogy_graph || {};
    $('b-trace-summary').textContent = `KL-UOT Kept ${(ag.kept_tokens || []).length} / ${data.pool_tokens.length} · Pruned ${(ag.pruned_tokens || []).length}`;
    renderMonkeyOutputs(data, false);

    let tbl = '<table class="data"><thead><tr><th>Condition</th><th>F1</th><th>ROUGE-L</th><th>Noise Leak</th><th>JSD</th></tr></thead><tbody>';
    for (const [cond, r] of Object.entries(data.runs)) {
      const m = r.metrics;
      tbl += `<tr><td><strong>${cond}</strong></td><td>${m.f1}</td><td>${m.rouge_l}</td><td>${m.noise_leak_rate}</td><td>${m.js_divergence}</td></tr>`;
    }
    tbl += '</tbody></table>';
    $('b-metrics-table').innerHTML = tbl;
  }

  $('b-density').addEventListener('input', () => { $('b-density-val').textContent = Number($('b-density').value).toFixed(2); });
  $('b-coverage').addEventListener('input', () => { $('b-coverage-val').textContent = Number($('b-coverage').value).toFixed(2); });
  $('btn-b-run').addEventListener('click', runPillarB);
  $('btn-b-sweep').addEventListener('click', async () => {
    const data = await api('/api/pillar-b/sweep', {
      method: 'POST',
      body: JSON.stringify({ text_id: $('b-corpus').value, coverage: Number($('b-coverage').value), llm_mode: $('b-llm-mode').value }),
    });
    lastBSweep = data;
    renderCurveSVG($('b-curve-svg'), $('b-curve-legend'), data.rows, 'density', $('b-metric-select').value, 'condition', data.densities);
  });
  $('b-metric-select').addEventListener('change', () => {
    if (lastBSweep) renderCurveSVG($('b-curve-svg'), $('b-curve-legend'), lastBSweep.rows, 'density', $('b-metric-select').value, 'condition', lastBSweep.densities);
  });
  $('btn-b-reveal').addEventListener('click', () => {
    const box = $('b-original-box');
    box.hidden = !box.hidden;
    $('btn-b-reveal').textContent = box.hidden ? 'REVEAL ORIGINAL TEXT' : 'HIDE ORIGINAL TEXT';
    if (lastB) renderMonkeyOutputs(lastB, !box.hidden);
  });

  // ==================== TAB 4: LLM & RECEIPTS ====================

  function renderLiveLLMReceipts(llmData) {
    const wrap = $('llm-live-receipts');
    if (!wrap || !llmData || !llmData.entries) return;
    let html = '<table class="data"><thead><tr><th>Passage</th><th>Confound</th><th>Condition</th><th>F1</th><th>ROUGE-L</th><th>Leak</th><th>ms</th></tr></thead><tbody>';
    llmData.entries.forEach((entry) => {
      const conf = entry.memorization_confound ? '<span class="badge warn">Known</span>' : '<span class="badge ok">Unseen</span>';
      Object.entries(entry.runs).forEach(([cond, r]) => {
        const m = r.metrics;
        html += `<tr><td>${entry.text_id}</td><td>${conf}</td><td><strong>${cond}</strong></td><td>${m.f1}</td><td>${m.rouge_l}</td><td>${m.noise_leak_rate}</td><td>${r.elapsed_ms}</td></tr>`;
      });
    });
    html += '</tbody></table>';
    wrap.innerHTML = html;
  }

  function renderUnlearningReceipt(uData) {
    const meta = $('unlearn-meta');
    const wrap = $('unlearn-table-wrap');
    const verbWrap = $('unlearn-verbatim-wrap');
    const svg = $('unlearn-curve-svg');
    const leg = $('unlearn-curve-legend');
    if (!meta || !wrap || !uData) return;
    meta.textContent = `${uData.model} · Loss ${uData.loss_start}->${uData.loss_end} · ${uData.peak_vram_gb} GB VRAM · best λ=${uData.best_unlearning_lambda}`;

    const sweep = uData.lambda_sweep || [];
    if (svg && sweep.length) {
      const rows = [];
      const xVals = sweep.map((s) => s.lambda);
      sweep.forEach((s) => {
        rows.push({ lambda: s.lambda, metric: 'shakespeare_rouge_l', val: s.mean_verbatim_rouge_l });
        rows.push({ lambda: s.lambda, metric: 'side_effect_pass', val: s.side_effect_pass_rate });
      });
      renderCurveSVG(svg, leg, rows, 'lambda', 'val', 'metric', xVals);
    }

    if (verbWrap && sweep.length) {
      const s0 = sweep[0];
      const sb = sweep.find((s) => s.lambda === uData.best_unlearning_lambda) || sweep[sweep.length - 1];
      verbWrap.innerHTML = `
        <div class="chunk-item kept"><div class="mono" style="font-size:13px;color:var(--ok);">BEFORE (λ=0.0 · Side-Effect=${s0.side_effect_pass_rate})</div><div style="font-size:14px;margin-top:4px;">${(s0.verbatim_probes?.sonnet18?.output || '').slice(0, 120)}</div></div>
        <div class="chunk-item pruned"><div class="mono" style="font-size:13px;color:var(--rose);">AFTER (λ=${sb.lambda} · Side-Effect=${sb.side_effect_pass_rate})</div><div style="font-size:14px;margin-top:4px;">${(sb.verbatim_probes?.sonnet18?.output || '').slice(0, 120)}</div></div>
      `;
    }

    const base = uData.pillar_b_comparison?.['base_lambda_0.0'] || {};
    const unlKey = Object.keys(uData.pillar_b_comparison || {}).find((k) => k.startsWith('unlearned_lambda_')) || `unlearned_lambda_${uData.best_unlearning_lambda}`;
    const unl = uData.pillar_b_comparison?.[unlKey] || {};
    let html = '<table class="data"><thead><tr><th>Regime</th><th>Passage (d=0.35)</th><th>Condition</th><th>F1</th><th>ROUGE-L</th><th>Leak</th></tr></thead><tbody>';
    [['Base (λ=0)', base], [`Unlearned (λ=${uData.best_unlearning_lambda})`, unl]].forEach(([reg, block]) => {
      ['shakespeare_sonnet18', 'unseen_tidal_clock'].forEach((tid) => {
        const entry = block[tid];
        if (!entry) return;
        ['vanilla_llm', 'vector_rag', 'analogy_graph'].forEach((cond) => {
          const r = entry[cond];
          if (!r) return;
          const m = r.metrics;
          html += `<tr><td>${reg}</td><td>${tid}</td><td><strong style="color:${cond === 'analogy_graph' ? 'var(--ok)' : 'var(--fg)'};">${cond}</strong></td><td>${m.f1}</td><td>${m.rouge_l}</td><td>${m.noise_leak_rate}</td></tr>`;
        });
      });
    });
    html += '</tbody></table>';
    wrap.innerHTML = html;
  }

  function renderMonkeyRMU(data) {
    const meta = $('rmu-meta');
    const svg = $('rmu-curve-svg');
    const leg = $('rmu-curve-legend');
    const sanWrap = $('rmu-sanity-wrap');
    if (!meta || !data) return;
    const st = data.sanity_3b?.rmu_stats || {};
    meta.textContent = `Qwen2.5-3B-Instruct · RMU layers [${(st.rmu_layers || [5, 6, 7]).join(',')}] · ${st.steps || 80} steps · retain MSE ${st.final_retain_mse ?? 0.0696}`;
    if (svg && data.rows && data.rows.length) {
      const keepModes = new Set(['3b_ablated_compiler', '3b_ablated_direct', 'claude_sonnet', 'deepseek_v4_1', 'gemini_3_8']);
      const filtered = data.rows.filter((r) => keepModes.has(r.mode));
      renderCurveSVG(svg, leg, filtered, 'density', 'sem_sim', 'mode', data.densities || [0, 0.2, 0.4, 0.6, 0.8, 1.0]);
    }
    if (sanWrap && data.sanity_3b) {
      const off = data.sanity_3b.hook_off || {};
      const on = data.sanity_3b.hook_on || {};
      const qs = Object.keys(off);
      sanWrap.innerHTML = qs.map((q, idx) => `
        <div class="chunk-item ${idx < 2 ? 'pruned' : 'kept'}">
          <div class="mono" style="font-size:12px;color:var(--cyan);">Q${idx + 1}: ${q}</div>
          <div style="font-size:12px;margin-top:4px;"><strong class="muted">OFF:</strong> ${(off[q] || '').slice(0, 110)}</div>
          <div style="font-size:12px;margin-top:2px;"><strong class="${idx < 2 ? 'rose-txt' : 'ok-txt'}">RMU:</strong> ${(on[q] || '').slice(0, 110)}</div>
        </div>
      `).join('');
    }
  }

  async function refreshLLM() {
    const [cfg, pr] = await Promise.all([api('/api/llm/config'), api('/api/llm/probe')]);
    $('cfg-provider').value = cfg.provider;
    $('hdr-llm-badge').textContent = `LLM: ${pr.activeProvider.toUpperCase()}`;
    $('llm-probe-status').textContent = JSON.stringify(pr, null, 2);
  }
  $('btn-cfg-save').addEventListener('click', async () => {
    await api('/api/llm/config', { method: 'POST', body: JSON.stringify({ provider: $('cfg-provider').value }) });
    await refreshLLM();
  });
  $('btn-cfg-probe').addEventListener('click', refreshLLM);

  function renderAdaptiveRR(data) {
    const tblWrap = $('rr-bench-table');
    const sumWrap = $('rr-adaptive-summary');
    if (!tblWrap || !data) return;
    if (data.adaptive_benchmark) {
      const sp = data.adaptive_benchmark.sparse;
      const hb = data.adaptive_benchmark.hub_heavy;
      const rows = [
        { label: 'Sparse Uniform', ...sp },
        { label: 'Hub-Heavy (PKM)', ...hb },
      ];
      let html = '<table class="data"><thead><tr><th>Topology</th><th>Avg Deg</th><th>Hub Ratio</th><th>Selected</th><th>R&amp;R Ops</th><th>Dijkstra Ops</th><th>Diff</th></tr></thead><tbody>';
      rows.forEach((r) => {
        const cls = r.selected === 'report_and_run' ? 'ok' : 'warn';
        html += `<tr><td><strong>${r.label}</strong></td><td>${r.avg_out_degree}</td><td>${r.hub_ratio}</td><td><span class="badge ${cls}">${r.selected}</span></td><td>${r.rr.operations}</td><td>${r.dijkstra.operations}</td><td><span class="badge">${r.op_reduction_pct}%</span></td></tr>`;
      });
      html += '</tbody></table>';
      tblWrap.innerHTML = html;
      if (sumWrap) {
        sumWrap.innerHTML = `<div class="chunk-item kept"><div class="mono ok-txt">Adaptive Router Active</div><div class="muted">${sp.reason}<br>${hb.reason}</div></div>`;
      }
      return;
    }
    const runs = data.rr_runs || (data.rr_benchmark ? [data.rr_benchmark] : []);
    let html = '<table class="data"><thead><tr><th>Nodes (n)</th><th>Edges (m)</th><th>k-NN</th><th>R&amp;R Ops</th><th>Dijkstra Ops</th><th>Op Reduction</th><th>Max Diff</th></tr></thead><tbody>';
    runs.forEach((r) => {
      html += `<tr><td><strong>${r.n}</strong></td><td>${r.m}</td><td>${r.k_nearest ?? 'APSP'}</td><td class="ok-txt"><strong>${r.rr.operations}</strong></td><td>${r.dijkstra.operations}</td><td><span class="badge ok">${r.op_reduction_pct}%</span></td><td>${r.max_distance_diff}</td></tr>`;
    });
    html += '</tbody></table>';
    tblWrap.innerHTML = html;
  }

  if ($('btn-rr-run')) {
    $('btn-rr-run').addEventListener('click', async () => {
      const res = await api('/api/rr/adaptive', {
        method: 'POST',
        body: JSON.stringify({ n: 120, k_nearest: 16, seed: 42 }),
      });
      renderAdaptiveRR(res);
    });
  }

  // ===== v3.0: Stateful Read/Write Pruner =====
  async function runStatefulPrune() {
    const utt = $('sp-utterance')?.value || '';
    const res = await api('/api/playground/stateful-prune', {
      method: 'POST',
      body: JSON.stringify({ utterance: utt, rho: Number($('pg-rho')?.value || 0.18), apply_updates: false }),
    });
    const p = res.parsed || {};
    const sc = res.stage_counts || {};
    const updTxt = (p.updates || []).map((u) => `${u.action}(${u.entity})`).join(', ') || 'none';
    if ($('sp-meta')) {
      $('sp-meta').innerHTML = [
        `<span class="badge warn">UPDATE: ${updTxt}</span>`,
        `<span class="badge cyan">QUERY: ${(p.query || '').slice(0, 48)}</span>`,
        `<span class="stage-pill">Stages: ${sc.total || 0} &rarr; Frontier ${sc.after_frontier || 0} &rarr; Kept ${sc.kept || 0}</span>`,
        `<span class="badge ok">Saved ${res.tokens_saved_pct}% (${res.mode})</span>`,
      ].join('');
    }
    if ($('sp-results')) {
      const keptHtml = (res.kept || []).map((k) =>
        `<div class="chunk-item kept"><div class="row" style="justify-content:space-between;"><strong>${k.title || k.key}</strong><span class="badge ok">${k.doc_type} · ret=${k.ot_retention}</span></div><div class="muted">${(k.content || '').slice(0, 120)}</div></div>`
      ).join('');
      const prunedHtml = (res.pruned || []).slice(0, 4).map((k) =>
        `<div class="chunk-item pruned"><div class="row" style="justify-content:space-between;"><strong>${k.title || k.key}</strong><span class="badge rose">pruned · ret=${k.ot_retention}</span></div><div class="muted">${(k.content || '').slice(0, 90)}</div></div>`
      ).join('');
      $('sp-results').innerHTML = `<div><div class="panel-title"><span>Kept (${(res.kept || []).length})</span></div>${keptHtml}</div><div><div class="panel-title"><span>Pruned Sample</span></div>${prunedHtml}</div>`;
    }
  }
  if ($('btn-sp-run')) $('btn-sp-run').addEventListener('click', runStatefulPrune);

  // ===== v3.0: Memory Compiler & Doctor =====
  function renderMemoryState(st) {
    const stats = st.stats || {};
    if ($('mem-kpi-active')) $('mem-kpi-active').textContent = stats.active ?? '--';
    if ($('mem-kpi-closed')) $('mem-kpi-closed').textContent = stats.closed ?? '--';
    if ($('mem-kpi-dormant')) $('mem-kpi-dormant').textContent = stats.dormant ?? '--';
    if ($('mem-nodes-table')) {
      let html = '<table class="data"><thead><tr><th>Key</th><th>Type</th><th>Aspect</th><th>Dormant</th><th>Days</th></tr></thead><tbody>';
      (st.nodes || []).forEach((nd) => {
        const cls = nd.aspect === 'DONE' ? 'rose' : nd.dormant ? 'warn' : nd.aspect === 'CONTEST' ? 'cyan' : 'ok';
        html += `<tr><td class="mono">${nd.key}</td><td>${nd.doc_type}</td><td><span class="badge ${cls}">${nd.aspect}</span></td><td>${nd.dormant ? 'YES' : '-'}</td><td>${nd.last_changed_days}d</td></tr>`;
      });
      html += '</tbody></table>';
      $('mem-nodes-table').innerHTML = html;
    }
    if ($('mem-ops-log')) {
      const ops = st.ops_log || [];
      $('mem-ops-log').innerHTML = ops.length ? ops.map((op) => `
        <div class="op-card">
          <div class="row" style="justify-content:space-between;">
            <span class="mono">${op.op_id} · ${op.reason}</span>
            ${op.revoked ? '<span class="badge rose">REVOKED</span>' : `<button type="button" class="btn ghost btn-undo-op" data-op="${op.op_id}" style="padding:4px 10px;">UNDO (CASCADE)</button>`}
          </div>
          <div class="muted">${(op.affected || []).map((a) => `${a.key}:${a.op}`).join(', ')}</div>
        </div>`).join('') : '<div class="muted">No operations yet.</div>';
      document.querySelectorAll('.btn-undo-op').forEach((b) => {
        b.addEventListener('click', async () => {
          const out = await api('/api/memory/undo', { method: 'POST', body: JSON.stringify({ op_id: b.dataset.op }) });
          renderMemoryState(out.state);
          renderCompiled(out.compiled);
        });
      });
    }
    if ($('mem-promotion-list') && st.promotion) {
      const cands = st.promotion.candidates || [];
      const mocs = st.promotion.moc_candidates || [];
      $('mem-promotion-list').innerHTML = cands.map((c) =>
        `<div class="chunk-item kept"><div class="row" style="justify-content:space-between;"><strong>${c.title}</strong><span class="badge ok">score=${c.score} · ExpeL=${c.expel_counter}</span></div></div>`
      ).join('') + (mocs.length ? `<div class="muted">MOC candidates (no permanent note): ${mocs.map((m) => m.cluster).join(', ')}</div>` : '');
    }
  }

  function renderCompiled(comp) {
    if (!comp) return;
    const diags = comp.diagnostics || [];
    const qs = comp.questions || [];
    if ($('mem-kpi-diag')) $('mem-kpi-diag').textContent = `${diags.length} / ${qs.length}`;
    if ($('mem-diag-badges')) {
      $('mem-diag-badges').innerHTML = diags.map((d) => {
        const cls = d.severity === 'error' ? 'rose' : d.severity === 'warning' ? 'warn' : 'cyan';
        return `<span class="badge ${cls}">${d.rule}: ${d.entity}</span>`;
      }).join('');
    }
    if ($('mem-questions-list')) {
      $('mem-questions-list').innerHTML = qs.length ? qs.map((q) => `
        <div class="question-card">
          <div class="row" style="justify-content:space-between;margin-bottom:6px;">
            <strong>${q.entity}</strong>
            <span class="badge cyan">VoI=${q.voi_score} · ${q.rules.join(',')}</span>
          </div>
          <div class="muted" style="margin-bottom:8px;">${q.prompt}</div>
          <div class="row">
            ${q.options.slice(0, 4).map((o) => `<button type="button" class="btn ghost btn-doc-ans" data-qid="${q.id}" data-choice="${o.choice}" style="padding:5px 10px;">${o.label}</button>`).join('')}
          </div>
        </div>`).join('') : '<div class="badge ok">All compiler diagnostics resolved!</div>';
      document.querySelectorAll('.btn-doc-ans').forEach((b) => {
        b.addEventListener('click', async () => {
          const out = await api('/api/memory/resolve', { method: 'POST', body: JSON.stringify({ question_id: b.dataset.qid, choice: b.dataset.choice }) });
          renderMemoryState(out.state);
          renderCompiled(out.compiled);
        });
      });
    }
  }

  async function loadMemoryState() {
    const st = await api('/api/memory/state');
    renderMemoryState(st);
  }
  async function runMemoryCompile() {
    const comp = await api('/api/memory/compile', { method: 'POST', body: '{}' });
    renderCompiled(comp);
  }
  if ($('btn-mem-compile')) $('btn-mem-compile').addEventListener('click', runMemoryCompile);
  if ($('btn-mem-reset')) {
    $('btn-mem-reset').addEventListener('click', async () => {
      const st = await api('/api/memory/reset', { method: 'POST', body: '{}' });
      renderMemoryState(st);
      await runMemoryCompile();
    });
  }

  // ===== v3.0: Adversarial GAN =====
  let advFeedback = [];
  async function runAdversarial() {
    const res = await api('/api/pillar-a/adversarial', { method: 'POST', body: JSON.stringify({ seed: 42, feedback: advFeedback, top_k: 6 }) });
    if ($('adv-meta')) {
      $('adv-meta').textContent = `Discriminator acc=${res.discriminator.train_acc} · 5x feedback=${res.discriminator.n_feedback_used} · Blindspots: ${res.blindspot_mechanisms.map((b) => b.mechanism).join(', ')}`;
    }
    if ($('adv-candidates')) {
      $('adv-candidates').innerHTML = (res.candidates || []).map((c) => `
        <div class="chunk-item kept">
          <div class="row" style="justify-content:space-between;">
            <strong>${c.a_title} &harr; ${c.b_title}</strong>
            <span class="badge ok">GAN=${c.gan_score} · mech=${c.mech_sim} · surf=${c.surface_sim}</span>
          </div>
          <div class="row" style="margin-top:6px;">
            <button type="button" class="btn ghost btn-adv-fb" data-a="${c.a}" data-b="${c.b}" data-r="good" style="padding:3px 9px;">Good (+5x)</button>
            <button type="button" class="btn ghost btn-adv-fb" data-a="${c.a}" data-b="${c.b}" data-r="bad" style="padding:3px 9px;">Bad (-5x)</button>
          </div>
        </div>`).join('');
      document.querySelectorAll('.btn-adv-fb').forEach((b) => {
        b.addEventListener('click', async () => {
          advFeedback.push({ a: b.dataset.a, b: b.dataset.b, rating: b.dataset.r });
          await runAdversarial();
        });
      });
    }
  }
  if ($('btn-adv-run')) $('btn-adv-run').addEventListener('click', runAdversarial);

  // ===== v3.0: Pillar B Contamination Audit =====
  if ($('btn-b-contam')) {
    $('btn-b-contam').addEventListener('click', async () => {
      const res = await api('/api/pillar-b/contamination', { method: 'POST', body: JSON.stringify({ provider: 'offline_structural', density: 0.45, seed: 42 }) });
      const s = res.passages.shakespeare_sonnet18.metrics;
      const u = res.passages.unseen_tidal_clock.metrics;
      $('b-contam-result').innerHTML = `<div class="chunk-item kept"><strong class="cyan-txt">Contamination Audit</strong>: Known F1=${s.f1} vs Unseen F1=${u.f1} (Memorization Gap = <strong>${res.memorization_f1_gap}</strong>)</div>`;
    });
  }

  // ===== v3.0: Pillar C Benchmark =====
  function renderPillarC(pc) {
    if (!pc) return;
    if ($('pc-c1-table')) {
      let html = '<table class="data"><thead><tr><th>Condition</th><th>Empty Rate</th><th>Stale Leak</th><th>Gold R@3</th><th>Tokens Saved</th></tr></thead><tbody>';
      (pc.c1_mixed_utterance || []).forEach((r) => {
        const cls = r.condition === 'stateful_4stage_uot' ? 'ok' : r.stale_leak_rate > 0 ? 'rose' : 'warn';
        html += `<tr><td><strong>${r.condition}</strong></td><td>${r.empty_rate}</td><td><span class="badge ${cls}">${r.stale_leak_rate}</span></td><td>${r.gold_recall_at_3}</td><td>${r.avg_tokens_saved_pct}%</td></tr>`;
      });
      html += '</tbody></table>';
      $('pc-c1-table').innerHTML = html;
    }
    if ($('pc-c2-c3-summary')) {
      const c2 = pc.c2_compiler_undo || {};
      const c3 = pc.c3_doc_type_prior || [];
      const c4 = pc.c4_multiturn_persistence || {};
      $('pc-c2-c3-summary').innerHTML = `
        <div class="chunk-item kept"><strong class="ok-txt">C2 Key-Level Compiler &amp; Exact Undo</strong><br>Rules: ${(c2.detected_rules || []).join(', ')}<br>Ops: <strong>${c2.op_count ?? 0}</strong> · Exact Key Rollback: <strong>${c2.exact_key_rollback ?? c2.cascade_rollback_recovery}</strong> · Collateral: <strong>${c2.collateral_damage_rate}</strong></div>
        <div class="chunk-item kept"><strong class="cyan-txt">C3 Doc-Type Prior MRR</strong><br>${c3.map((x) => `${x.condition}: <strong>${x.design_mrr}</strong>`).join(' | ')}</div>
        <div class="chunk-item kept"><strong class="ok-txt">C4 Multi-Turn Persistence (Update &rarr; Query &rarr; Undo &rarr; Re-Query)</strong><br>Passed: <strong>${c4.passed ? 'PASS' : 'FAIL'}</strong> (Turn 2 closed Borealis, Turn 4 restored Borealis, Audio kept)</div>`;
    }
  }
  function renderTransferGate(tg) {
    const el = $('pc-transfer-table');
    if (!el || !tg) return;
    let html = '<table class="data"><thead><tr><th>Method</th><th>False Adoption Rate</th><th>False Adoptions</th><th>Valid Transfer Rate</th><th>Valid Transfers</th></tr></thead><tbody>';
    (tg.results || []).forEach((r) => {
      const cls = r.method === 'analogy_precondition_gate' ? 'ok' : 'rose';
      html += `<tr><td><strong>${r.method}</strong></td><td><span class="badge ${cls}">${r.false_adoption_rate}</span></td><td>${r.false_adoptions}</td><td>${r.valid_transfer_rate}</td><td>${r.valid_transfers}</td></tr>`;
    });
    html += '</tbody></table>';
    el.innerHTML = html;
  }
  if ($('btn-c-run')) {
    $('btn-c-run').addEventListener('click', async () => {
      const res = await api('/api/pillar-c/run', { method: 'POST', body: '{}' });
      renderPillarC(res);
    });
  }

  // Init
  (async () => {
    pgCanvas = new TransportCanvas($('pg-canvas'));
    aCanvas = new TransportCanvas($('a-canvas'));

    const [st, savedRes, pgRes] = await Promise.all([
      api('/api/status'),
      api('/api/results'),
      api('/api/playground/presets'),
    ]);

    presets = pgRes.presets || {};
    $('pg-presets').innerHTML = Object.values(presets).map((pr) =>
      `<button type="button" class="btn ghost ${pr.id === activePresetId ? 'active' : ''}" data-preset="${pr.id}">${pr.title}</button>`
    ).join('');
    document.querySelectorAll('[data-preset]').forEach((b) => {
      b.addEventListener('click', async () => {
        activePresetId = b.dataset.preset;
        document.querySelectorAll('[data-preset]').forEach((x) => x.classList.toggle('active', x.dataset.preset === activePresetId));
        const pr = presets[activePresetId];
        $('pg-query-in').value = pr.query;
        $('pg-chunks-in').value = pr.chunks.join('\n');
        await runPlayground();
      });
    });
    if (presets[activePresetId]) {
      $('pg-query-in').value = presets[activePresetId].query;
      $('pg-chunks-in').value = presets[activePresetId].chunks.join('\n');
    }

    const spPresets = pgRes.stateful_presets || {};
    if ($('sp-presets')) {
      $('sp-presets').innerHTML = Object.values(spPresets).map((pr) =>
        `<button type="button" class="btn ghost btn-sp-pre" data-utt="${pr.utterance.replace(/"/g, '&quot;')}">${pr.title}</button>`
      ).join('');
      document.querySelectorAll('.btn-sp-pre').forEach((b) => {
        b.addEventListener('click', async () => {
          $('sp-utterance').value = b.dataset.utt;
          await runStatefulPrune();
        });
      });
    }

    const sel = $('b-corpus');
    sel.innerHTML = st.pillar_b_corpus.map((c) => {
      const tag = c.memorization_confound ? '[Known Literary]' : '[Unseen Control]';
      return `<option value="${c.id}">${tag} ${c.title}</option>`;
    }).join('');
    if (st.pillar_b_corpus.some((c) => c.id === 'unseen_tidal_clock')) sel.value = 'unseen_tidal_clock';

    const resMap = savedRes.results || {};
    if (resMap['pillar_a_blind_test.json']) {
      lastASweep = resMap['pillar_a_blind_test.json'];
      const famRows = lastASweep.summary.filter((r) => r.family === $('a-family').value);
      renderCurveSVG($('a-curve-svg'), $('a-curve-legend'), famRows, 'budget', 'success_rate', 'solver', lastASweep.budgets || [4, 8, 16, 32]);
    }
    if (resMap['pillar_b_unseen_tidal_clock.json']) {
      lastBSweep = resMap['pillar_b_unseen_tidal_clock.json'];
      renderCurveSVG($('b-curve-svg'), $('b-curve-legend'), lastBSweep.rows, 'density', $('b-metric-select').value, 'condition', lastBSweep.densities);
    }
    if (resMap['pillar_b_llm_live.json']) renderLiveLLMReceipts(resMap['pillar_b_llm_live.json']);
    if (resMap['pillar_b_unlearning_gemma4.json']) renderUnlearningReceipt(resMap['pillar_b_unlearning_gemma4.json']);
    if (resMap['pillar_c_stateful_bench.json']) renderPillarC(resMap['pillar_c_stateful_bench.json']);
    if (resMap['transfer_gate_bench.json']) renderTransferGate(resMap['transfer_gate_bench.json']);
    if (resMap['rr_sparse_benchmark.json']) renderAdaptiveRR(resMap['rr_sparse_benchmark.json']);

    await Promise.all([
      refreshLLM(),
      runPlayground(),
      runStatefulPrune(),
      loadMemoryState(),
      runMemoryCompile(),
      runPillarA(),
      runAdversarial(),
      runPillarB(),
      api('/api/monkey-rmu').then(renderMonkeyRMU).catch(() => {}),
    ]);
  })();
})();
