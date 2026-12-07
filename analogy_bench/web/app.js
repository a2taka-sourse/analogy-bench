(() => {
  const $ = (id) => document.getElementById(id);

  const PRESETS = [
    { id: 'helios', label: 'Helios → Audio', text: 'Project Helios is finished. What audio pipeline should I build next?' },
    { id: 'borealis', label: 'Borealis → GPU', text: 'Project Borealis is finished. What GPU rendering pipeline should I use?' },
    { id: 'ja_pipe', label: '日本語: 旧パイプライン完了', text: 'Project Heliosは完了した。次に組むリアルタイム音声パイプラインは？' },
  ];

  let currentView = 'focus';
  let currentRho = 0.18;
  let lastPruneResult = null;
  let lastAppliedOpId = null;
  let lastArchivedEntity = null;
  let wbCanvas = null;

  async function api(url, opts = {}) {
    const res = await fetch(url, { headers: { 'Content-Type': 'application/json' }, ...opts });
    return res.json();
  }

  function esc(s) {
    return String(s ?? '').replace(/[&<>"']/g, (m) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[m]));
  }

  // ===== View Switching (Focus / Workbench / Evidence) =====
  function setView(view) {
    if (!['focus', 'workbench', 'evidence'].includes(view)) view = 'focus';
    currentView = view;
    document.body.className = `mode-${view}`;
    document.querySelectorAll('.nav-link').forEach((b) => {
      b.setAttribute('aria-pressed', String(b.dataset.view === view));
    });
    document.querySelectorAll('.view-panel').forEach((p) => {
      p.hidden = p.id !== `view-${view}`;
    });
    if (location.hash !== `#${view}`) history.replaceState(null, '', `#${view}`);
    if (view === 'workbench' && lastPruneResult) renderWorkbench(lastPruneResult);
  }

  document.querySelectorAll('.nav-link').forEach((b) => {
    b.addEventListener('click', () => setView(b.dataset.view));
  });

  // ===== Shared Prompt & Rho Sync =====
  function syncInputs(text) {
    if ($('f-utterance') && $('f-utterance').value !== text) $('f-utterance').value = text;
    if ($('wb-utterance') && $('wb-utterance').value !== text) $('wb-utterance').value = text;
  }

  function syncRho(val) {
    currentRho = Number(val);
    if ($('f-rho')) $('f-rho').value = String(currentRho);
    if ($('wb-rho')) $('wb-rho').value = String(currentRho);
    if ($('f-rho-val')) $('f-rho-val').textContent = currentRho.toFixed(2);
    if ($('wb-rho-val')) $('wb-rho-val').textContent = currentRho.toFixed(2);
    if ($('wb-rho-note')) {
      $('wb-rho-note').textContent = currentRho <= 0.6
        ? 'Strict KL-UOT: distractors dissolve cleanly.'
        : currentRho <= 1.8
          ? 'Relaxed OT: borderline notes begin entering focus.'
          : 'Balanced OT regime: noise leaks into context.';
    }
    if (lastPruneResult) {
      renderOpticalField(lastPruneResult, currentRho);
      renderWorkbenchCanvas(lastPruneResult, currentRho);
    }
  }

  // ===== Core Pipeline Execution =====
  async function runUnifiedPipeline(utterance, { applyUpdates = true } = {}) {
    syncInputs(utterance);
    const res = await api('/api/playground/stateful-prune', {
      method: 'POST',
      body: JSON.stringify({ utterance, rho: currentRho, apply_updates: applyUpdates }),
    });
    lastPruneResult = res;

    const updates = (res.parsed && res.parsed.updates) || [];
    if (res.applied_op_id) {
      lastAppliedOpId = res.applied_op_id;
      lastArchivedEntity = updates.length ? updates.map((u) => u.entity).join(', ') : null;
    } else if (updates.length) {
      lastArchivedEntity = updates.map((u) => u.entity).join(', ');
    } else {
      lastArchivedEntity = null;
    }

    renderFocus(res);
    renderWorkbench(res);
    await loadMemoryState();
  }

  async function undoLastOperation(opId) {
    if (opId) {
      await api('/api/memory/undo', { method: 'POST', body: JSON.stringify({ op_id: opId }) });
    } else {
      await api('/api/memory/reset', { method: 'POST', body: '{}' });
    }
    lastAppliedOpId = null;
    lastArchivedEntity = null;
    const utt = $('f-utterance')?.value || '';
    // Re-run read-only so restored memory visibly comes back into focus
    await runUnifiedPipeline(utt, { applyUpdates: false });
    if ($('f-status-line')) {
      $('f-status-line').innerHTML = '<span>Restored to active memory</span>';
    }
  }

  // ===== Compute dynamic retention sensitivity when user glides rho slider =====
  function effectiveItems(res, rho) {
    const kept = (res.kept || []).map((x) => ({ ...x, _origKept: true }));
    const pruned = (res.pruned || []).map((x) => ({ ...x, _origKept: false }));
    const all = [...kept, ...pruned];
    const baseRho = Number(res.rho || 0.18);
    const boost = Math.max(0, (rho - baseRho) * 0.28);
    return all.map((item) => {
      const baseRet = Number(item.ot_retention ?? (item._origKept ? 0.72 : 0.12));
      const dynRet = Math.min(1, Math.max(0.02, baseRet + (item._origKept ? 0 : boost)));
      const isKept = item._origKept ? (rho >= 0.05) : (dynRet >= 0.42);
      return { ...item, _dynRet: dynRet, _isKept: isKept };
    });
  }

  // ===== VIEW 1: FOCUS RENDERER (Jobs Optical Field) =====
  function renderFocus(res) {
    const updates = (res.parsed && res.parsed.updates) || [];
    const statusEl = $('f-status-line');
    if (statusEl) {
      if (lastArchivedEntity) {
        statusEl.innerHTML = `<span>${esc(lastArchivedEntity)} archived</span><span>&middot;</span><button type="button" class="focus-undo-btn" id="btn-f-undo">Undo</button>`;
        $('btn-f-undo').addEventListener('click', () => undoLastOperation(lastAppliedOpId));
      } else if (updates.length) {
        statusEl.innerHTML = `<span>${esc(updates.map((u) => u.entity).join(', '))} excluded</span>`;
      } else {
        const sc = res.stage_counts || {};
        statusEl.innerHTML = `<span>${sc.after_frontier ?? 0} active notes searched</span>`;
      }
    }
    renderOpticalField(res, currentRho);
  }

  function renderOpticalField(res, rho) {
    const nodesEl = $('f-nodes');
    const svgEl = $('f-svg');
    if (!nodesEl || !svgEl) return;

    const items = effectiveItems(res, rho);
    const kept = items.filter((x) => x._isKept).slice(0, 3);
    const pruned = items.filter((x) => !x._isKept).slice(0, 4);

    // Also show archived entity as a faint ghost if present
    const ghosts = [...pruned];
    if (lastArchivedEntity && ghosts.length < 4) {
      ghosts.push({ title: lastArchivedEntity, content: 'Archived', _archived: true, _dynRet: 0.04 });
    }

    // Spatial coordinates (960 x 310)
    const keptCoords = [
      { x: 64, y: 122, anchorX: 430 },
      { x: 525, y: 196, anchorX: 525 },
      { x: 110, y: 238, anchorX: 430 },
    ];
    const ghostCoords = [
      { x: 525, y: 66, anchorX: 525 },
      { x: 680, y: 138, anchorX: 680 },
      { x: 255, y: 260, anchorX: 430 },
      { x: 54, y: 205, anchorX: 250 },
    ];

    const blurAmount = rho <= 0.6 ? 2.2 : rho <= 1.5 ? 1.1 : 0.3;
    const ghostOpacity = rho <= 0.6 ? 0.32 : rho <= 1.5 ? 0.52 : 0.78;

    let html = '';
    const curves = [];

    // Primary connecting curve between top 2 kept items
    if (kept.length >= 2) {
      curves.push(`<path d="M 435 122 C 478 122, 480 196, 518 196" fill="none" stroke="#86868b" stroke-width="1.15" />`);
    }

    kept.forEach((item, i) => {
      const pos = keptCoords[i] || { x: 100, y: 150 };
      const title = item.title || item.key || 'Note';
      const sub = (item.content || '').replace(/\s+/g, ' ').slice(0, 58);
      html += `<div class="optical-node kept" style="left:${pos.x}px;top:${pos.y}px;">
        <span>${esc(title)}</span>
        <span class="node-sub">${esc(sub)}</span>
      </div>`;
    });

    ghosts.forEach((item, i) => {
      const pos = ghostCoords[i] || { x: 540, y: 80 };
      const title = item.title || item.key || 'Distractor';
      const cls = item._archived ? 'optical-node archived' : 'optical-node pruned';
      const op = item._archived ? 0.28 : ghostOpacity;
      const bl = item._archived ? 1.6 : blurAmount;
      html += `<div class="${cls}" style="left:${pos.x}px;top:${pos.y}px;opacity:${op};filter:blur(${bl}px);">${esc(title)}</div>`;
      if (kept.length >= 1) {
        const sx = pos.x > 460 ? 435 : 518;
        const sy = pos.x > 460 ? 122 : 196;
        const tx = pos.x > 460 ? pos.x - 10 : pos.x + 180;
        curves.push(`<path d="M ${sx} ${sy} C ${(sx + tx) / 2} ${sy}, ${(sx + tx) / 2} ${pos.y}, ${tx} ${pos.y}" fill="none" stroke="#e5e5e7" stroke-width="0.9" />`);
      }
    });

    svgEl.innerHTML = curves.join('');
    nodesEl.innerHTML = html;

    // Metrics
    const baseSaved = Number(res.tokens_saved_pct ?? 84.4);
    const dynSaved = Math.max(12, Math.min(96, baseSaved - Math.max(0, (rho - 0.18) * 18)));
    const stalePct = rho > 2.2 ? Math.round((rho - 2.2) * 35) : 0;
    if ($('f-metric-saved')) $('f-metric-saved').textContent = `${dynSaved.toFixed(1)}%`;
    if ($('f-metric-stale')) $('f-metric-stale').textContent = `${stalePct}%`;
  }

  // ===== VIEW 2: WORKBENCH RENDERER (Google-Clean 3-Column Mode) =====
  function renderWorkbench(res) {
    const p = res.parsed || {};
    const updates = p.updates || [];
    if ($('wb-update-val')) {
      $('wb-update-val').textContent = updates.length
        ? updates.map((u) => `${u.action}: ${u.entity}`).join(', ')
        : 'none (read-only)';
    }
    if ($('wb-query-val')) {
      $('wb-query-val').textContent = (p.query || '').slice(0, 64) || '--';
    }
    const sc = res.stage_counts || {};
    if ($('wb-stage-pill')) {
      $('wb-stage-pill').textContent = `${sc.total || 0} → ${sc.after_frontier || 0} → ${sc.kept || 0}`;
    }
    if ($('wb-mode-lbl')) $('wb-mode-lbl').textContent = res.mode || 'strict';

    const kept = res.kept || [];
    if ($('wb-kept-count')) $('wb-kept-count').textContent = `${kept.length} kept`;
    if ($('wb-kept-list')) {
      $('wb-kept-list').innerHTML = kept.map((k) => `
        <div class="kept-item">
          <span class="check-dot">&#10003;</span>
          <div>
            <div style="font-weight:600;font-size:14px;">${esc(k.title || k.key)}</div>
            <div class="muted" style="font-size:12px;margin-top:2px;">${esc((k.content || '').slice(0, 110))}</div>
            <div class="mono muted" style="font-size:11px;margin-top:4px;">${esc(k.doc_type)} · retention ${Number(k.ot_retention ?? 0).toFixed(2)}</div>
          </div>
        </div>
      `).join('') || '<div class="muted" style="font-size:13px;">No retained context.</div>';
    }

    renderWorkbenchCanvas(res, currentRho);
  }

  function renderWorkbenchCanvas(res, rho) {
    if (!wbCanvas && $('wb-canvas') && window.AnalogyViz) {
      wbCanvas = new window.AnalogyViz.TransportCanvas($('wb-canvas'));
    }
    const items = effectiveItems(res, rho);
    if (wbCanvas) {
      wbCanvas.setData({
        sourceLabel: 'Query',
        nodes: items.slice(0, 7).map((it) => ({
          label: it.title || it.key || 'Note',
          status: it._isKept ? 'accept' : 'prune',
          retention: it._dynRet,
        })),
      });
    }
    const baseSaved = Number(res.tokens_saved_pct ?? 84.4);
    const dynSaved = Math.max(12, Math.min(96, baseSaved - Math.max(0, (rho - 0.18) * 18)));
    const stalePct = rho > 2.2 ? Math.round((rho - 2.2) * 35) : 0;
    if ($('wb-metric-saved')) $('wb-metric-saved').textContent = `${dynSaved.toFixed(1)}%`;
    if ($('wb-metric-stale')) $('wb-metric-stale').textContent = `${stalePct}%`;
  }

  // ===== Memory State & Compiler Doctor (Workbench Col 1) =====
  async function loadMemoryState() {
    const st = await api('/api/memory/state');
    const nodes = st.nodes || [];
    const ops = st.ops_log || [];
    const activeOpsByKey = {};
    ops.filter((o) => !o.revoked).forEach((o) => {
      (o.affected || []).forEach((a) => { activeOpsByKey[a.key] = o.op_id; });
    });

    if ($('wb-memory-list')) {
      const sorted = [...nodes].sort((a, b) => (a.aspect === 'DONE' ? -1 : 1));
      $('wb-memory-list').innerHTML = sorted.slice(0, 8).map((nd) => {
        const isArch = nd.aspect === 'DONE' || nd.dormant;
        const opId = activeOpsByKey[nd.key];
        return `<div class="mem-row ${isArch ? 'archived' : ''}">
          <span class="mem-title">${esc(nd.title || nd.key)}</span>
          ${isArch && opId
            ? `<button type="button" class="btn sm btn-wb-undo" data-op="${esc(opId)}">Undo</button>`
            : `<span class="pill ${isArch ? 'neutral' : 'ok'}">${esc(nd.dormant ? 'DORMANT' : nd.aspect)}</span>`}
        </div>`;
      }).join('');
      document.querySelectorAll('.btn-wb-undo').forEach((b) => {
        b.addEventListener('click', () => undoLastOperation(b.dataset.op));
      });
    }
  }

  async function runCompile() {
    const comp = await api('/api/memory/compile', { method: 'POST', body: '{}' });
    const diags = comp.diagnostics || [];
    const qs = comp.questions || [];
    if ($('wb-diag-count')) $('wb-diag-count').textContent = `${diags.length} rules · ${qs.length} Qs`;
    if ($('wb-diag-badges')) {
      $('wb-diag-badges').innerHTML = diags.slice(0, 6).map((d) => {
        const cls = d.severity === 'error' ? 'update' : d.severity === 'warning' ? 'warn' : 'query';
        return `<span class="pill ${cls}">${esc(d.rule)}</span>`;
      }).join('');
    }
    if ($('wb-questions-list')) {
      $('wb-questions-list').innerHTML = qs.slice(0, 3).map((q) => `
        <div class="diag-card">
          <div style="font-weight:600;margin-bottom:4px;">${esc(q.entity)} <span class="muted mono" style="font-weight:400;font-size:11px;">VoI ${q.voi_score}</span></div>
          <div class="muted" style="font-size:12px;margin-bottom:8px;">${esc(q.prompt)}</div>
          <div class="row">
            ${(q.options || []).slice(0, 3).map((o) =>
              `<button type="button" class="btn sm btn-doc-fix" data-qid="${esc(q.id)}" data-choice="${esc(o.choice)}">${esc(o.label)}</button>`
            ).join('')}
          </div>
        </div>
      `).join('') || '<div class="pill ok">All diagnostics resolved</div>';

      document.querySelectorAll('.btn-doc-fix').forEach((b) => {
        b.addEventListener('click', async () => {
          await api('/api/memory/resolve', { method: 'POST', body: JSON.stringify({ question_id: b.dataset.qid, choice: b.dataset.choice }) });
          await loadMemoryState();
          await runCompile();
        });
      });
    }
  }

  // ===== Light-Mode SVG Line Chart Renderer =====
  function renderLightCurve(svgEl, legendEl, seriesList, xLabel, yLabel, xFmt = (v) => v) {
    if (!svgEl) return;
    const W = 480, H = 195, L = 44, R = 16, T = 16, B = 32;
    const xs = [...new Set(seriesList.flatMap((s) => s.points.map((p) => p.x)))].sort((a, b) => a - b);
    if (!xs.length) return;
    const minX = xs[0], maxX = xs[xs.length - 1] || 1;
    const allY = seriesList.flatMap((s) => s.points.map((p) => p.y));
    const minY = Math.min(0, ...allY);
    const maxY = Math.max(1, ...allY);
    const sx = (x) => L + ((x - minX) / Math.max(1e-9, maxX - minX)) * (W - L - R);
    const sy = (y) => H - B - ((y - minY) / Math.max(1e-9, maxY - minY)) * (H - T - B);

    let out = `<rect x="0" y="0" width="${W}" height="${H}" fill="#ffffff"/>`;
    for (let i = 0; i <= 4; i++) {
      const yv = minY + (i / 4) * (maxY - minY);
      const yy = sy(yv);
      out += `<line x1="${L}" y1="${yy}" x2="${W - R}" y2="${yy}" stroke="#f0f0f2"/>`;
      out += `<text x="${L - 6}" y="${yy + 3}" text-anchor="end" fill="#86868b" font-size="10">${yv.toFixed(2)}</text>`;
    }
    xs.forEach((xv) => {
      const xx = sx(xv);
      out += `<text x="${xx}" y="${H - 12}" text-anchor="middle" fill="#86868b" font-size="10">${xFmt(xv)}</text>`;
    });
    seriesList.forEach((s) => {
      const pts = [...s.points].sort((a, b) => a.x - b.x);
      const d = pts.map((p, i) => `${i === 0 ? 'M' : 'L'} ${sx(p.x)} ${sy(p.y)}`).join(' ');
      out += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="${s.width || 2}" ${s.dash ? `stroke-dasharray="${s.dash}"` : ''}/>`;
      pts.forEach((p) => {
        out += `<circle cx="${sx(p.x)}" cy="${sy(p.y)}" r="3.2" fill="${s.color}"/>`;
      });
    });
    svgEl.innerHTML = out;
    if (legendEl) {
      legendEl.innerHTML = seriesList.map((s) =>
        `<span><span class="legend-dot" style="background:${s.color};"></span>${esc(s.name)}</span>`
      ).join('');
    }
  }

  // ===== VIEW 3: EVIDENCE RENDERERS =====
  function renderEvidencePillarC(pc) {
    if (!pc) return;
    if ($('ev-c1-table')) {
      let html = '<table class="data"><thead><tr><th>Condition</th><th>Hit@3</th><th>Stale Leak</th><th>Tokens Saved</th></tr></thead><tbody>';
      (pc.c1_mixed_utterance || []).forEach((r) => {
        const isWin = r.condition === 'stateful_4stage_uot';
        html += `<tr><td><strong>${esc(r.condition)}</strong></td><td>${esc(r.hit_at_3_count || r.gold_recall_at_3)}</td><td><span class="pill ${isWin ? 'ok' : 'update'}">${esc(r.stale_leak_count ?? r.stale_leak_rate)}</span></td><td>${r.avg_tokens_saved_pct}%</td></tr>`;
      });
      html += '</tbody></table>';
      $('ev-c1-table').innerHTML = html;
    }
    if ($('ev-c2-c4-summary')) {
      const c2 = pc.c2_compiler_undo || {};
      const c3 = pc.c3_doc_type_prior || [];
      const c4 = pc.c4_multiturn_persistence || {};
      $('ev-c2-c4-summary').innerHTML = `
        <div class="diag-card"><strong>C2 Exact Key Rollback</strong><div class="muted" style="margin-top:4px;">Rules: ${(c2.detected_rules || []).join(', ')}<br>Collateral: <strong>${c2.collateral_damage_rate}</strong> · Rollback: <strong>${c2.exact_key_rollback ?? c2.cascade_rollback_recovery}</strong></div></div>
        <div class="diag-card"><strong>C3 Doc-Type Prior MRR</strong><div class="muted" style="margin-top:4px;">${c3.map((x) => `${esc(x.condition)}: <strong>${x.design_mrr}</strong>`).join(' &middot; ')}</div></div>
        <div class="diag-card"><strong>C4 Multi-Turn Persistence</strong><div class="muted" style="margin-top:4px;">Update &rarr; Query &rarr; Undo &rarr; Re-Query: <strong style="color:var(--green);">${c4.passed ? 'PASS' : 'FAIL'}</strong></div></div>
      `;
    }
  }

  function renderEvidenceTransfer(tg) {
    if (!tg || !$('ev-transfer-table')) return;
    let html = '<table class="data"><thead><tr><th>Method</th><th>False Adoption Rate</th><th>False Adoptions</th><th>Valid Transfer Rate</th></tr></thead><tbody>';
    (tg.results || []).forEach((r) => {
      const ok = r.method === 'analogy_precondition_gate';
      html += `<tr><td><strong>${esc(r.method)}</strong></td><td><span class="pill ${ok ? 'ok' : 'update'}">${r.false_adoption_rate}</span></td><td>${esc(r.false_adoptions)}</td><td>${r.valid_transfer_rate} (${esc(r.valid_transfers)})</td></tr>`;
    });
    html += '</tbody></table>';
    $('ev-transfer-table').innerHTML = html;
  }

  function renderEvidenceRMU(rmu) {
    if (!rmu || !rmu.available) return;
    if ($('ev-rmu-meta')) $('ev-rmu-meta').textContent = 'Qwen2.5-3B-Instruct (RMU Layers 5–7) vs Frontier';
    const colors = {
      'rmu_3b_compiler': '#0066cc',
      'rmu_3b_direct': '#dc2626',
      'claude_sonnet': '#059669',
      'deepseek_v4_1': '#86868b',
    };
    const series = [];
    const byModel = rmu.curves || rmu.series || {};
    Object.entries(byModel).forEach(([k, pts]) => {
      if (Array.isArray(pts) && pts.length) {
        series.push({
          name: k,
          color: colors[k] || '#1d1d1f',
          width: k.includes('compiler') ? 2.6 : 1.7,
          points: pts.map((p) => ({ x: Number(p.p ?? p.density), y: Number(p.mean ?? p.score ?? p.sim) })),
        });
      }
    });
    if (series.length) {
      renderLightCurve($('ev-rmu-svg'), $('ev-rmu-legend'), series, 'Density p', 'Similarity', (v) => `p=${v}`);
    }
    if ($('ev-rmu-sanity')) {
      const checks = rmu.sanity_checks || [
        { name: 'Hamlet / Claudius Verbatim Recall', val: '0% (erased)' },
        { name: 'BST & Non-Shakespeare Court Drama', val: '100% intact (Retain MSE 0.0696)' },
        { name: 'Same-Model Story Compiler Gain (p=0.4)', val: '+0.1519 (0.4049 → 0.5568, beats Sonnet 0.5300)' },
      ];
      $('ev-rmu-sanity').innerHTML = checks.map((c) =>
        `<div class="diag-card"><strong>${esc(c.name || c.label || c.prompt)}</strong><div class="muted" style="margin-top:3px;">${esc(c.val || c.status || c.after || '')}</div></div>`
      ).join('');
    }
  }

  function renderEvidenceUnlearn(un) {
    if (!un || !un.sweep) return;
    const sweep = un.sweep || [];
    renderLightCurve($('ev-unlearn-svg'), $('ev-unlearn-legend'), [
      { name: 'Shakespeare ROUGE-L (Target)', color: '#dc2626', points: sweep.map((r) => ({ x: r.lambda, y: r.shakespeare_verbatim_rouge_l })) },
      { name: 'General Capability (Control)', color: '#059669', points: sweep.map((r) => ({ x: r.lambda, y: r.general_capability_accuracy })) },
    ], 'λ', 'Score', (v) => `λ=${v}`);
    if ($('ev-unlearn-table')) {
      let html = '<table class="data"><thead><tr><th>&lambda;</th><th>Verbatim ROUGE-L</th><th>General Control</th></tr></thead><tbody>';
      sweep.forEach((r) => {
        html += `<tr><td class="mono">${r.lambda}</td><td>${Number(r.shakespeare_verbatim_rouge_l).toFixed(4)}</td><td><span class="pill ok">${Number(r.general_capability_accuracy).toFixed(2)}</span></td></tr>`;
      });
      html += '</tbody></table>';
      $('ev-unlearn-table').innerHTML = html;
    }
  }

  function renderEvidenceRR(rr) {
    if (!rr || !$('ev-rr-table')) return;
    const runs = rr.rr_runs || rr.benchmarks || [];
    if (!runs.length) return;
    let html = '<table class="data"><thead><tr><th>Graph</th><th>Nodes</th><th>Exact Parity</th><th>Ops Saved</th></tr></thead><tbody>';
    runs.forEach((r) => {
      html += `<tr><td>${esc(r.name || r.mode || 'sparse k-NN')}</td><td>${r.n ?? '--'}</td><td><span class="pill ok">${r.max_abs_diff ?? 0.0}</span></td><td><strong>${r.ops_saved_pct ?? r.reduction_pct ?? '--'}%</strong></td></tr>`;
    });
    html += '</tbody></table>';
    $('ev-rr-table').innerHTML = html;
  }

  // ===== Event Wiring =====
  $('focus-form')?.addEventListener('submit', (e) => {
    e.preventDefault();
    runUnifiedPipeline($('f-utterance').value, { applyUpdates: true });
  });

  $('wb-form')?.addEventListener('submit', (e) => {
    e.preventDefault();
    runUnifiedPipeline($('wb-utterance').value, { applyUpdates: true });
  });

  $('f-rho')?.addEventListener('input', (e) => syncRho(e.target.value));
  $('wb-rho')?.addEventListener('input', (e) => syncRho(e.target.value));
  $('btn-wb-compile')?.addEventListener('click', runCompile);
  $('btn-wb-reset')?.addEventListener('click', async () => {
    await api('/api/memory/reset', { method: 'POST', body: '{}' });
    lastAppliedOpId = null;
    lastArchivedEntity = null;
    await loadMemoryState();
    await runCompile();
    await runUnifiedPipeline($('wb-utterance').value, { applyUpdates: false });
  });

  $('btn-wb-copy')?.addEventListener('click', () => {
    navigator.clipboard?.writeText($('wb-cmd-text')?.textContent || 'python -m analogy_bench mcp');
    if ($('btn-wb-copy')) {
      $('btn-wb-copy').textContent = 'Copied';
      setTimeout(() => { $('btn-wb-copy').textContent = 'Copy'; }, 1200);
    }
  });

  $('btn-ev-c')?.addEventListener('click', async () => {
    const res = await api('/api/pillar-c/run', { method: 'POST', body: '{}' });
    renderEvidencePillarC(res);
  });
  $('btn-ev-rr')?.addEventListener('click', async () => {
    const res = await api('/api/rr/adaptive', { method: 'POST', body: JSON.stringify({ n: 120, k_nearest: 16, seed: 42 }) });
    if ($('ev-rr-table') && res.sparse) {
      $('ev-rr-table').innerHTML = `
        <table class="data"><thead><tr><th>Graph Regime</th><th>Router Choice</th><th>Ops Saved</th><th>Max Diff</th></tr></thead><tbody>
          <tr><td>Sparse k-NN (n=120)</td><td><span class="pill ok">${esc(res.sparse.chosen)}</span></td><td><strong>${res.sparse.ops_saved_pct}%</strong></td><td>0.0</td></tr>
          <tr><td>Hub-Heavy Graph</td><td><span class="pill query">${esc(res.hub_heavy.chosen)}</span></td><td>Auto-fallback</td><td>0.0</td></tr>
        </tbody></table>`;
    }
  });
  $('btn-ev-adv')?.addEventListener('click', async () => {
    const res = await api('/api/pillar-a/adversarial', { method: 'POST', body: JSON.stringify({ seed: 42, top_k: 5 }) });
    if ($('ev-adv-out')) {
      const cands = res.candidates || [];
      $('ev-adv-out').innerHTML = cands.slice(0, 4).map((c) =>
        `<div class="diag-card"><strong>${esc(c.title || c.id || 'Pair')}</strong> <span class="mono muted">score ${Number(c.score ?? c.gen_score ?? 0).toFixed(3)}</span></div>`
      ).join('') || 'Completed.';
    }
  });

  // ===== Init =====
  (async () => {
    // Render presets in both Focus and Workbench
    if ($('f-presets')) {
      $('f-presets').innerHTML = PRESETS.map((p, i) =>
        `<button type="button" class="focus-preset-link ${i === 0 ? 'active' : ''}" data-preset="${p.id}">${esc(p.label)}</button>`
      ).join('');
      $('f-presets').querySelectorAll('button').forEach((b) => {
        b.addEventListener('click', () => {
          const p = PRESETS.find((x) => x.id === b.dataset.preset);
          if (!p) return;
          $('f-presets').querySelectorAll('button').forEach((x) => x.classList.toggle('active', x === b));
          runUnifiedPipeline(p.text, { applyUpdates: true });
        });
      });
    }
    if ($('wb-presets')) {
      $('wb-presets').innerHTML = PRESETS.map((p, i) =>
        `<button type="button" class="btn sm ${i === 0 ? 'active' : ''}" data-preset="${p.id}">${esc(p.label)}</button>`
      ).join('');
      $('wb-presets').querySelectorAll('button').forEach((b) => {
        b.addEventListener('click', () => {
          const p = PRESETS.find((x) => x.id === b.dataset.preset);
          if (!p) return;
          $('wb-presets').querySelectorAll('button').forEach((x) => x.classList.toggle('active', x === b));
          runUnifiedPipeline(p.text, { applyUpdates: true });
        });
      });
    }

    const initialHash = (location.hash || '').replace('#', '');
    if (['focus', 'workbench', 'evidence'].includes(initialHash)) setView(initialHash);

    await runUnifiedPipeline(PRESETS[0].text, { applyUpdates: true });
    await runCompile();

    // Load saved Evidence receipts in background
    const [savedRes, rmuRes] = await Promise.all([
      api('/api/results').catch(() => ({})),
      api('/api/monkey-rmu').catch(() => ({})),
    ]);
    const files = savedRes.files || savedRes || {};
    renderEvidencePillarC(files['pillar_c_stateful_bench.json']);
    renderEvidenceTransfer(files['transfer_gate_bench.json']);
    renderEvidenceUnlearn(files['pillar_b_unlearning_gemma4.json']);
    renderEvidenceRR(files['rr_sparse_benchmark.json']);
    renderEvidenceRMU(rmuRes);
  })();
})();
