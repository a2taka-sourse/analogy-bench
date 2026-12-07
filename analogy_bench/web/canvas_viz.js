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
      this.nodes = [];
      this.sourceLabel = 'Query';
      this.sourceSub = 'KL-UOT';
      this.particles = [];
      this.t = 0;
      this._raf = null;
      this._start();
    }

    setData({ sourceLabel, sourceSub, nodes }) {
      this.sourceLabel = sourceLabel || 'Query';
      this.sourceSub = sourceSub || '';
      this.nodes = nodes || [];
      this.particles = [];
      this.nodes.forEach((nd, idx) => {
        if (nd.status === 'accept') {
          for (let k = 0; k < 3; k++) {
            this.particles.push({ idx, phase: k / 3, speed: 0.0055 + (idx % 3) * 0.0012 });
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
      if (!c) return;
      const dpr = window.devicePixelRatio || 1;
      const w = c.clientWidth || 420;
      const h = c.clientHeight || 230;
      if (c.width !== Math.round(w * dpr) || c.height !== Math.round(h * dpr)) {
        c.width = Math.round(w * dpr);
        c.height = Math.round(h * dpr);
      }
      const ctx = this.ctx;
      ctx.save();
      ctx.scale(dpr, dpr);
      ctx.clearRect(0, 0, w, h);

      ctx.fillStyle = '#ffffff';
      ctx.fillRect(0, 0, w, h);

      const n = this.nodes.length;
      if (!n) {
        ctx.fillStyle = '#86868b';
        ctx.font = '13px -apple-system, Inter, sans-serif';
        ctx.textAlign = 'center';
        ctx.fillText('Run a query to inspect KL-UOT transport mass', w / 2, h / 2);
        ctx.restore();
        return;
      }

      const sx = 64;
      const sy = h / 2;
      const tx = w - 155;
      const padY = 24;
      const spanY = Math.max(1, h - padY * 2);

      // Edges
      this.nodes.forEach((nd, idx) => {
        const ny = n === 1 ? h / 2 : padY + (idx / (n - 1)) * spanY;
        const isAcc = nd.status === 'accept';
        const ret = Math.max(0, Math.min(1, Number(nd.retention ?? 0)));
        ctx.beginPath();
        ctx.moveTo(sx + 10, sy);
        const cx1 = sx + (tx - sx) * 0.42;
        const cx2 = sx + (tx - sx) * 0.62;
        ctx.bezierCurveTo(cx1, sy, cx2, ny, tx - 10, ny);
        if (isAcc) {
          ctx.strokeStyle = `rgba(0, 102, 204, ${0.32 + ret * 0.58})`;
          ctx.lineWidth = 1.2 + ret * 1.8;
        } else {
          ctx.strokeStyle = 'rgba(210, 210, 215, 0.55)';
          ctx.lineWidth = 0.85;
        }
        ctx.stroke();
      });

      // Flowing subtle particles on kept edges
      this.particles.forEach((pt) => {
        pt.phase = (pt.phase + pt.speed) % 1;
        const nd = this.nodes[pt.idx];
        if (!nd) return;
        const ny = n === 1 ? h / 2 : padY + (pt.idx / (n - 1)) * spanY;
        const u = pt.phase;
        const inv = 1 - u;
        const cx1 = sx + (tx - sx) * 0.42;
        const cx2 = sx + (tx - sx) * 0.62;
        const px = inv * inv * inv * (sx + 10) + 3 * inv * inv * u * cx1 + 3 * inv * u * u * cx2 + u * u * u * (tx - 10);
        const py = inv * inv * inv * sy + 3 * inv * inv * u * sy + 3 * inv * u * u * ny + u * u * u * ny;
        ctx.beginPath();
        ctx.arc(px, py, 2.4, 0, Math.PI * 2);
        ctx.fillStyle = '#0066cc';
        ctx.fill();
      });

      // Source node
      ctx.beginPath();
      ctx.arc(sx, sy, 8, 0, Math.PI * 2);
      ctx.fillStyle = '#ffffff';
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = '#0066cc';
      ctx.stroke();

      ctx.fillStyle = '#1d1d1f';
      ctx.font = '600 12px -apple-system, Inter, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText(this.sourceLabel, sx, sy + 24);

      // Target nodes
      this.nodes.forEach((nd, idx) => {
        const ny = n === 1 ? h / 2 : padY + (idx / (n - 1)) * spanY;
        const isAcc = nd.status === 'accept';
        ctx.beginPath();
        ctx.arc(tx, ny, isAcc ? 5.5 : 4, 0, Math.PI * 2);
        ctx.fillStyle = '#ffffff';
        ctx.fill();
        ctx.lineWidth = isAcc ? 2 : 1.2;
        ctx.strokeStyle = isAcc ? '#0066cc' : '#d2d2d7';
        ctx.stroke();

        ctx.textAlign = 'left';
        ctx.fillStyle = isAcc ? '#1d1d1f' : '#a1a1a6';
        ctx.font = `${isAcc ? '500' : '400'} 12px -apple-system, Inter, sans-serif`;
        const lbl = (nd.label || '').slice(0, 21);
        ctx.fillText(lbl, tx + 13, ny + 4);
      });

      ctx.restore();
    }
  }

  window.AnalogyViz = { unbalancedSinkhornKL, TransportCanvas };
})();
