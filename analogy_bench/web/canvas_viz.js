(() => {
  // 1:1 client-side KL-Relaxed Unbalanced Optimal Transport for 60fps live rho phase-transition
  function logSumExp(arr) {
    let m = -Infinity;
    for (let i = 0; i < arr.length; i++) if (arr[i] > m) m = arr[i];
    if (!Number.isFinite(m)) return -Infinity;
    let s = 0;
    for (let i = 0; i < arr.length; i++) s += Math.exp(arr[i] - m);
    return m + Math.log(s);
  }

  function unbalancedSinkhornKL(costMat, eps = 0.06, rhoA = 0.18, rhoB = 0.25, nIters = 120) {
    const n = costMat.length;
    const m = n ? costMat[0].length : 0;
    if (!n || !m) return { P: [], retentions: [] };
    const logA = Math.log(1 / n);
    const logB = Math.log(1 / m);
    const tauA = rhoA / (rhoA + eps);
    const tauB = rhoB / (rhoB + eps);
    const K = costMat.map((row) => row.map((c) => -c / eps));
    let f = new Array(n).fill(0);
    let g = new Array(m).fill(0);
    for (let it = 0; it < nIters; it++) {
      for (let i = 0; i < n; i++) {
        const row = new Array(m);
        for (let j = 0; j < m; j++) row[j] = K[i][j] + g[j];
        f[i] = tauA * (logA - logSumExp(row));
      }
      for (let j = 0; j < m; j++) {
        const col = new Array(n);
        for (let i = 0; i < n; i++) col[i] = K[i][j] + f[i];
        g[j] = tauB * (logB - logSumExp(col));
      }
    }
    const P = new Array(n);
    const retentions = new Array(n);
    for (let i = 0; i < n; i++) {
      P[i] = new Array(m);
      let rowSum = 0;
      for (let j = 0; j < m; j++) {
        const v = Math.exp(K[i][j] + f[i] + g[j]);
        P[i][j] = v;
        rowSum += v;
      }
      retentions[i] = rowSum * n;
    }
    return { P, retentions };
  }

  class TransportCanvas {
    constructor(canvasEl) {
      this.canvas = canvasEl;
      this.ctx = canvasEl.getContext('2d');
      this.nodes = []; // { id, label, sub, status: 'accept'|'prune'|'idle', retention }
      this.sourceLabel = 'QUERY';
      this.sourceSub = 'KL-UOT';
      this.particles = [];
      this.t = 0;
      this._raf = null;
      this._start();
    }

    setData({ sourceLabel, sourceSub, nodes }) {
      this.sourceLabel = sourceLabel || 'QUERY';
      this.sourceSub = sourceSub || '';
      this.nodes = nodes || [];
      this.particles = [];
      this.nodes.forEach((nd, idx) => {
        if (nd.status === 'accept') {
          for (let k = 0; k < 4; k++) {
            this.particles.push({ idx, phase: k / 4, speed: 0.006 + (idx % 3) * 0.0015 });
          }
        }
      });
    }

    _start() {
      const loop = () => {
        this.t += 0.016;
        this.draw();
        this._raf = requestAnimationFrame(loop);
      };
      this._raf = requestAnimationFrame(loop);
    }

    draw() {
      const c = this.canvas;
      const dpr = window.devicePixelRatio || 1;
      const w = c.clientWidth || 720;
      const h = c.clientHeight || 390;
      if (c.width !== Math.round(w * dpr) || c.height !== Math.round(h * dpr)) {
        c.width = Math.round(w * dpr);
        c.height = Math.round(h * dpr);
      }
      const ctx = this.ctx;
      ctx.save();
      ctx.scale(dpr, dpr);
      ctx.clearRect(0, 0, w, h);

      // Subtle observatory grid
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.05)';
      ctx.lineWidth = 1;
      for (let x = 0; x < w; x += 36) {
        ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke();
      }
      for (let y = 0; y < h; y += 36) {
        ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
      }

      const qx = 104;
      const qy = h / 2;
      const n = this.nodes.length;
      const cols = n > 6 ? 2 : 1;
      const rows = Math.max(1, Math.ceil(n / cols));

      const coords = this.nodes.map((nd, idx) => {
        const col = cols === 2 ? idx % 2 : 0;
        const row = cols === 2 ? Math.floor(idx / 2) : idx;
        const nx = cols === 2 ? w * 0.48 + col * (w * 0.27) : w * 0.65;
        const padY = 42;
        const spanY = Math.max(48, h - padY * 2);
        const ny = rows === 1 ? h / 2 : padY + (row / (rows - 1)) * spanY;
        return { x: nx, y: ny, nd };
      });

      // Draw Bezier transport veins
      coords.forEach(({ x, y, nd }) => {
        const isAcc = nd.status === 'accept';
        const isPru = nd.status === 'prune';
        ctx.save();
        ctx.beginPath();
        const cp1x = qx + (x - qx) * 0.45;
        const cp2x = qx + (x - qx) * 0.55;
        ctx.moveTo(qx + 36, qy);
        ctx.bezierCurveTo(cp1x, qy, cp2x, y, x - 112, y);
        if (isAcc) {
          ctx.strokeStyle = 'rgba(16, 185, 129, 0.85)';
          ctx.lineWidth = Math.max(2, Math.min(5, 1.5 + (nd.retention || 0.8) * 3));
          ctx.shadowColor = 'rgba(16, 185, 129, 0.55)';
          ctx.shadowBlur = 10;
        } else if (isPru) {
          ctx.strokeStyle = 'rgba(244, 63, 94, 0.35)';
          ctx.lineWidth = 1.4;
          ctx.setLineDash([5, 5]);
        } else {
          ctx.strokeStyle = 'rgba(148, 163, 184, 0.25)';
          ctx.lineWidth = 1.5;
        }
        ctx.stroke();
        ctx.restore();
      });

      // Animate mass particles along accepted veins
      this.particles.forEach((p) => {
        p.phase = (p.phase + p.speed) % 1;
        const tgt = coords[p.idx];
        if (!tgt) return;
        const t = p.phase;
        const x0 = qx + 36, y0 = qy;
        const x3 = tgt.x - 112, y3 = tgt.y;
        const x1 = qx + (tgt.x - qx) * 0.45, y1 = y0;
        const x2 = qx + (tgt.x - qx) * 0.55, y2 = y3;
        const u = 1 - t;
        const px = u*u*u*x0 + 3*u*u*t*x1 + 3*u*t*t*x2 + t*t*t*x3;
        const py = u*u*u*y0 + 3*u*u*t*y1 + 3*u*t*t*y2 + t*t*t*y3;
        ctx.save();
        ctx.beginPath();
        ctx.arc(px, py, 3.2, 0, Math.PI * 2);
        ctx.fillStyle = '#6ee7b7';
        ctx.shadowColor = '#10b981';
        ctx.shadowBlur = 10;
        ctx.fill();
        ctx.restore();
      });

      // Draw Query Hub
      ctx.save();
      const pulse = 38 + Math.sin(this.t * 2.5) * 3;
      ctx.beginPath();
      ctx.arc(qx, qy, pulse, 0, Math.PI * 2);
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.25)';
      ctx.lineWidth = 2;
      ctx.stroke();

      ctx.beginPath();
      ctx.arc(qx, qy, 34, 0, Math.PI * 2);
      ctx.fillStyle = '#0c1c33';
      ctx.strokeStyle = '#38bdf8';
      ctx.lineWidth = 2.5;
      ctx.shadowColor = 'rgba(56, 189, 248, 0.45)';
      ctx.shadowBlur = 14;
      ctx.fill();
      ctx.stroke();
      ctx.restore();

      ctx.fillStyle = '#f8fafc';
      ctx.font = '700 13px "Space Grotesk", sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText(this.sourceLabel, qx, qy - 3);
      ctx.fillStyle = '#38bdf8';
      ctx.font = '600 12px "JetBrains Mono", monospace';
      ctx.fillText(this.sourceSub, qx, qy + 15);

      // Draw candidate cards
      coords.forEach(({ x, y, nd }) => {
        const isAcc = nd.status === 'accept';
        const isPru = nd.status === 'prune';
        const bw = 224, bh = 48;
        const bx = x - 112, by = y - bh / 2;
        ctx.save();
        ctx.fillStyle = isAcc ? 'rgba(6, 78, 59, 0.72)' : isPru ? 'rgba(69, 10, 24, 0.65)' : 'rgba(15, 23, 42, 0.85)';
        ctx.strokeStyle = isAcc ? '#10b981' : isPru ? '#f43f5e' : '#334155';
        ctx.lineWidth = isAcc ? 2 : 1.2;
        ctx.beginPath();
        ctx.roundRect(bx, by, bw, bh, 8);
        ctx.fill();
        ctx.stroke();
        ctx.restore();

        ctx.fillStyle = '#f8fafc';
        ctx.font = '700 13px "Space Grotesk", sans-serif';
        ctx.textAlign = 'left';
        const lbl = (nd.label || '').slice(0, 24);
        ctx.fillText(lbl, bx + 12, by + 20);
        ctx.fillStyle = isAcc ? '#6ee7b7' : isPru ? '#fda4af' : '#b6c4d9';
        ctx.font = '600 12px "JetBrains Mono", monospace';
        ctx.fillText(nd.sub || '', bx + 12, by + 38);
      });

      ctx.restore();
    }
  }

  window.AnalogyCanvas = { TransportCanvas, unbalancedSinkhornKL };
})();
