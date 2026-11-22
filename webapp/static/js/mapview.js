/* MapView: the 2D mission map of one strategy (canvas).
 *
 * Layers, bottom to top: the photo; a heat overlay of the agent's belief over cells it has not looked at
 * yet (fixed scale: transparent at 0, red at >= 0.5 probability, so colours are comparable between
 * strategies and steps); a dim veil over searched cells; outcome marks (green ring = person found,
 * red cross = detector fired but nobody there, thin white = looked, nothing); the route from home with
 * the step number in each cell's corner; people (found = green, not found yet = dashed white, only
 * when "show people" is on); and the drone with its camera footprint while it looks.
 * Cells are row-major on the rows x cols grid; frame.pos = [row, col] in cell units, home = [-0.5, -0.5].
 */
(function () {
  const ROWL = "ABCDEFGHIJ";
  const cellName = (a, C) => `${ROWL[Math.floor(a / C)]}${(a % C) + 1}`;
  const HEAT = [[0, [255, 226, 110]], [0.45, [255, 150, 40]], [1, [240, 40, 80]]];
  const heatRGB = (v) => {
    for (let i = 1; i < HEAT.length; i++) if (v <= HEAT[i][0]) {
      const [a, ca] = HEAT[i - 1], [b, cb] = HEAT[i], u = (v - a) / (b - a);
      return ca.map((x, j) => Math.round(x + (cb[j] - x) * u));
    }
    return HEAT[HEAT.length - 1][1];
  };
  const HEAT_MAX = 0.5;
  const ease = (u) => (u < 0.5 ? 2 * u * u : 1 - Math.pow(-2 * u + 2, 2) / 2);

  class MapView {
    constructor(el, opts = {}) {
      this.el = el;
      this.opts = Object.assign({ heat: true, showPeople: true, numbers: true }, opts);
      this.canvas = document.createElement("canvas");
      this.canvas.className = "mapcanvas";
      el.appendChild(this.canvas);
      this.ctx = this.canvas.getContext("2d");
      this.off = document.createElement("canvas");
      this.hover = -1; this.onHover = null; this.onClick = null; this.mask = null; this.panel = null;
      new ResizeObserver(() => this.resize()).observe(el);
      this.resize();
      this.canvas.addEventListener("mousemove", (e) => { const a = this.cellAt(e); if (this.onHover) this.onHover(a, e, this); });
      this.canvas.addEventListener("mouseleave", (e) => { if (this.onHover) this.onHover(-1, e, this); });
      this.canvas.addEventListener("click", (e) => { const a = this.cellAt(e); if (a >= 0 && this.onClick) this.onClick(a, this); });
    }

    resize() {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      this.W = this.el.clientWidth || 400; this.H = this.el.clientHeight || 300;
      this.canvas.width = Math.round(this.W * dpr); this.canvas.height = Math.round(this.H * dpr);
      this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }

    setImage(img) { this.img = img; }
    /* d = {grid, panel:{name,color,frames}, cells?:{detector, fires}, upload?:bool} */
    setData(d) {
      Object.assign(this, d);
      this.R = d.grid.rows; this.C = d.grid.cols; this.n = this.R * this.C;
    }

    get cw() { return this.W / this.C; }
    get ch() { return this.H / this.R; }
    px(pos) { return [(pos[1] + 0.5) * this.cw, (pos[0] + 0.5) * this.ch]; }
    cellAt(e) {
      if (!this.R) return -1;
      const r = this.canvas.getBoundingClientRect();
      const c = Math.floor(((e.clientX - r.left) / r.width) * this.C), row = Math.floor(((e.clientY - r.top) / r.height) * this.R);
      return c >= 0 && c < this.C && row >= 0 && row < this.R ? row * this.C + c : -1;
    }
    frameIndex(t) { return this.panel ? Math.min(Math.floor(t + 1e-6), this.panel.frames.length - 1) : 0; }
    frame(t) { return this.panel.frames[this.frameIndex(t)]; }

    draw(t) {
      const g = this.ctx, W = this.W, H = this.H, cw = this.cw, ch = this.ch;
      g.clearRect(0, 0, W, H);
      if (this.img && this.img.complete && this.img.naturalWidth) g.drawImage(this.img, 0, 0, W, H);
      else { g.fillStyle = "#16203a"; g.fillRect(0, 0, W, H); }
      if (!this.panel) return;
      const k = this.frameIndex(t), fr = this.panel.frames[k], n = this.n, C = this.C;
      const visited = new Set(fr.visited), fired = new Set(fr.fired), hit = new Set(fr.hit);
      const now = performance.now() / 1000;

      // belief heat over cells not looked at yet
      if (this.opts.heat) {
        this.off.width = this.C; this.off.height = this.R;
        const o = this.off.getContext("2d"), im = o.createImageData(this.C, this.R);
        fr.belief.forEach((b, a) => {
          const v = Math.min(1, b / HEAT_MAX), [r, gg, bb] = heatRGB(v);
          im.data.set([r, gg, bb, visited.has(a) ? 0 : Math.round(255 * 0.68 * Math.pow(v, 0.75))], 4 * a);
        });
        o.putImageData(im, 0, 0);
        g.save(); g.imageSmoothingEnabled = true; g.imageSmoothingQuality = "high";
        g.drawImage(this.off, 0, 0, W, H); g.restore();
      }
      // searched cells dimmed; unreachable cells (play) darker
      for (let a = 0; a < n; a++) {
        const x = (a % C) * cw, y = Math.floor(a / C) * ch;
        if (visited.has(a)) { g.fillStyle = "rgba(4,8,18,0.42)"; g.fillRect(x, y, cw, ch); }
        else if (this.mask && !this.mask.has(a)) { g.fillStyle = "rgba(0,0,0,0.55)"; g.fillRect(x, y, cw, ch); }
      }
      // grid
      g.strokeStyle = "rgba(255,255,255,0.16)"; g.lineWidth = 1; g.beginPath();
      for (let c = 1; c < this.C; c++) { g.moveTo(c * cw, 0); g.lineTo(c * cw, H); }
      for (let r = 1; r < this.R; r++) { g.moveTo(0, r * ch); g.lineTo(W, r * ch); }
      g.stroke();

      // detector hits on an uploaded photo (all cells, independent of the route)
      if (this.upload && this.cells && this.opts.showFires) this.cells.fires.forEach((a) => {
        const x = (a % C) * cw, y = Math.floor(a / C) * ch;
        g.setLineDash([4, 3]); g.strokeStyle = "rgba(255,161,51,0.9)"; g.lineWidth = 1.5; g.strokeRect(x + 3, y + 3, cw - 6, ch - 6); g.setLineDash([]);
      });

      // block scans (altitude world)
      (fr.scanned || []).forEach((j) => {
        const bc = this.C / 2, br = Math.floor(j / bc), bcol = j % bc;
        const x = 2 * bcol * cw, y = 2 * br * ch;
        g.setLineDash([6, 4]); g.strokeStyle = "#22d3ee"; g.lineWidth = 2; g.strokeRect(x + 2, y + 2, 2 * cw - 4, 2 * ch - 4); g.setLineDash([]);
        this._tag(`scan ${(fr.scan_q[j] ?? 0).toFixed(2)}`, x + 2 * cw - 4, y + 2 * ch - 4);
      });

      // outcome marks + step numbers
      const order = [];
      fr.path.forEach((a, s) => { if (a < n) order.push([a, s + 1]); });
      order.forEach(([a, step]) => {
        const x = (a % C) * cw, y = Math.floor(a / C) * ch, cx = x + cw / 2, cy = y + ch / 2, m = Math.min(cw, ch);
        if (this.upload) {
          if (fired.has(a)) { this._ring(x, y, cw, ch, "#ffa133", 3); this._badge(cx, cy, m, "#ffa133", "!"); }
          else this._ring(x, y, cw, ch, "rgba(255,255,255,0.55)", 1.2);
        } else if (hit.has(a)) { this._ring(x, y, cw, ch, "#2ee88a", 3); }
        else if (fired.has(a)) { this._ring(x, y, cw, ch, "#ff4d4d", 2.5); this._cross(cx, cy, m * 0.16, "#ff4d4d"); }
        else this._ring(x, y, cw, ch, "rgba(255,255,255,0.55)", 1.2);
        if (this.opts.numbers) this._step(step, x + 3, y + 3, this.panel.color);
      });

      // highlighted set (linked from the numeric panels)
      if (this.highlight && this.highlight.cells) {
        const pulse = 0.55 + 0.45 * Math.sin(now * 6);
        g.save(); g.globalAlpha = pulse; g.strokeStyle = this.highlight.color; g.lineWidth = 3;
        this.highlight.cells.forEach((a) => { const x = (a % C) * cw, y = Math.floor(a / C) * ch; g.strokeRect(x + 2.5, y + 2.5, cw - 5, ch - 5); });
        g.globalAlpha = 0.18 * pulse; g.fillStyle = this.highlight.color;
        this.highlight.cells.forEach((a) => g.fillRect((a % C) * cw, Math.floor(a / C) * ch, cw, ch));
        g.restore();
      }
      // hover
      if (this.hover >= 0) {
        const a = this.hover, x = (a % C) * cw, y = Math.floor(a / C) * ch;
        g.strokeStyle = "#fff"; g.lineWidth = 2; g.strokeRect(x + 1, y + 1, cw - 2, ch - 2);
      }

      // route so far (+ the hop in progress)
      const pose = this._pose(t);
      const pts = [[0, 0]];
      for (let s = 1; s <= k; s++) pts.push(this.px(this.panel.frames[s].pos));
      pts.push([pose.x, pose.y]);
      g.lineJoin = "round"; g.lineCap = "round";
      g.strokeStyle = "rgba(0,0,0,0.6)"; g.lineWidth = 5; this._poly(pts);
      g.strokeStyle = this.panel.color; g.lineWidth = 2.6; this._poly(pts);

      // people
      if (this.opts.showPeople && fr.people && fr.people.length) {
        const per = {};
        fr.people.forEach((cells, p) => cells.forEach((a) => {
          const j = (per[a] = (per[a] || 0) + 1) - 1;
          const [x0, y0] = this.px([Math.floor(a / C), a % C]);
          const off = j * Math.min(cw, ch) * 0.22;
          this._person(x0 + off, y0 + off * 0.4, Math.min(cw, ch), !!fr.found[p], now);
        }));
      }

      // home pad
      g.fillStyle = "rgba(248,250,252,0.95)"; g.beginPath(); g.arc(0, 0, 17, 0, Math.PI / 2); g.lineTo(0, 0); g.fill();
      g.fillStyle = "#0b1020"; g.font = "700 10px Inter, sans-serif"; g.textAlign = "left"; g.textBaseline = "top"; g.fillText("H", 3, 3);

      // drone + camera footprint
      this._drone(pose, now);
    }

    _pose(t) {
      const f = this.panel.frames, last = f.length - 1, k = Math.min(Math.floor(t + 1e-6), last), u = Math.min(1, t - k);
      const pos = (fr) => (fr.path.length ? this.px(fr.pos) : [0, 0]);
      const A = pos(f[k]);
      if (k >= last) return { x: A[0], y: A[1], u: 1, done: true, a: f[k].path[f[k].path.length - 1] };
      const B = pos(f[k + 1]), e = ease(u);
      return { x: A[0] + (B[0] - A[0]) * e, y: A[1] + (B[1] - A[1]) * e, u, done: false,
               a: u > 0.5 ? f[k + 1].path[f[k + 1].path.length - 1] : f[k].path[f[k].path.length - 1] };
    }

    _drone(p, now) {
      const g = this.ctx, m = Math.min(this.cw, this.ch), s = m * 0.2, col = this.panel.color;
      const looking = (p.u < 0.12 || p.u > 0.9 || p.done) && p.a !== undefined;
      if (looking) {
        const scan = p.a >= this.n, w = (scan ? 2 : 1) * this.cw, h = (scan ? 2 : 1) * this.ch;
        const x = p.x - w / 2, y = p.y - h / 2, L = Math.min(w, h) * 0.22, pulse = 0.55 + 0.45 * Math.sin(now * 7);
        g.strokeStyle = scan ? `rgba(34,211,238,${pulse})` : `rgba(255,255,255,${pulse})`; g.lineWidth = 2.2;
        g.beginPath();
        [[x, y, 1, 1], [x + w, y, -1, 1], [x, y + h, 1, -1], [x + w, y + h, -1, -1]].forEach(([cx, cy, dx, dy]) => {
          g.moveTo(cx + dx * L, cy); g.lineTo(cx, cy); g.lineTo(cx, cy + dy * L);
        });
        g.stroke();
      }
      g.save(); g.translate(p.x, p.y);
      g.fillStyle = "rgba(0,0,0,0.35)"; g.beginPath(); g.ellipse(s * 0.35, s * 0.5, s * 1.25, s * 0.9, 0, 0, 7); g.fill();
      g.strokeStyle = "#0b1020"; g.lineWidth = s * 0.32;
      g.beginPath(); g.moveTo(-s, -s); g.lineTo(s, s); g.moveTo(s, -s); g.lineTo(-s, s); g.stroke();
      [[-1, -1], [1, -1], [-1, 1], [1, 1]].forEach(([dx, dy], i) => {
        g.fillStyle = "rgba(15,20,35,0.75)"; g.beginPath(); g.arc(dx * s, dy * s, s * 0.62, 0, 7); g.fill();
        const ang = now * 30 * (i % 2 ? 1 : -1);
        g.strokeStyle = "rgba(255,255,255,0.8)"; g.lineWidth = 1.4; g.beginPath();
        g.moveTo(dx * s + Math.cos(ang) * s * 0.55, dy * s + Math.sin(ang) * s * 0.55);
        g.lineTo(dx * s - Math.cos(ang) * s * 0.55, dy * s - Math.sin(ang) * s * 0.55); g.stroke();
      });
      g.fillStyle = col; g.strokeStyle = "#fff"; g.lineWidth = 1.6;
      g.beginPath(); g.arc(0, 0, s * 0.55, 0, 7); g.fill(); g.stroke();
      g.restore();
    }

    _person(x, y, m, found, now) {
      const g = this.ctx, r = m * 0.15;
      if (found) {
        g.fillStyle = "rgba(46,232,138,0.25)"; g.beginPath(); g.arc(x, y, r * (1.5 + 0.25 * Math.sin(now * 4)), 0, 7); g.fill();
        g.fillStyle = "#2ee88a"; g.strokeStyle = "#04130b"; g.lineWidth = 1.5; g.beginPath(); g.arc(x, y, r, 0, 7); g.fill(); g.stroke();
        g.strokeStyle = "#04130b"; g.lineWidth = 2; g.beginPath(); g.moveTo(x - r * 0.45, y); g.lineTo(x - r * 0.1, y + r * 0.38); g.lineTo(x + r * 0.5, y - r * 0.35); g.stroke();
      } else {
        g.setLineDash([3, 3]); g.strokeStyle = `rgba(255,255,255,${0.65 + 0.3 * Math.sin(now * 3)})`; g.lineWidth = 2;
        g.beginPath(); g.arc(x, y, r * 1.1, 0, 7); g.stroke(); g.setLineDash([]);
        g.fillStyle = "rgba(255,255,255,0.9)"; g.beginPath(); g.arc(x, y - r * 0.25, r * 0.22, 0, 7); g.fill();
        g.beginPath(); g.ellipse(x, y + r * 0.35, r * 0.32, r * 0.24, 0, Math.PI, 0); g.fill();
      }
    }

    _ring(x, y, w, h, color, lw) { const g = this.ctx; g.strokeStyle = color; g.lineWidth = lw; g.strokeRect(x + lw / 2 + 1, y + lw / 2 + 1, w - lw - 2, h - lw - 2); }
    _cross(cx, cy, r, color) {
      const g = this.ctx; g.lineCap = "round";
      g.strokeStyle = "rgba(0,0,0,0.6)"; g.lineWidth = 5; g.beginPath(); g.moveTo(cx - r, cy - r); g.lineTo(cx + r, cy + r); g.moveTo(cx + r, cy - r); g.lineTo(cx - r, cy + r); g.stroke();
      g.strokeStyle = color; g.lineWidth = 2.6; g.stroke();
    }
    _badge(cx, cy, m, color, txt) {
      const g = this.ctx, r = m * 0.13; g.fillStyle = color; g.beginPath(); g.arc(cx, cy, r, 0, 7); g.fill();
      g.fillStyle = "#1a0d00"; g.font = `800 ${Math.round(r * 1.3)}px Inter, sans-serif`; g.textAlign = "center"; g.textBaseline = "middle"; g.fillText(txt, cx, cy + 0.5);
    }
    _step(num, x, y, color) {
      const g = this.ctx, txt = String(num); g.font = "700 10px 'JetBrains Mono', monospace";
      const w = Math.max(15, g.measureText(txt).width + 7);
      g.fillStyle = color; this._rr(x, y, w, 14, 4); g.fill();
      const [r, gg, b] = [1, 3, 5].map((i) => parseInt(color.slice(i, i + 2), 16));
      g.fillStyle = 0.299 * r + 0.587 * gg + 0.114 * b > 160 ? "#0b1020" : "#fff";  // dark text on light pills
      g.textAlign = "center"; g.textBaseline = "middle"; g.fillText(txt, x + w / 2, y + 7.5);
    }
    _pill(txt, cx, cy, bg, fg) {
      const g = this.ctx; g.font = "700 11px 'JetBrains Mono', monospace";
      const w = g.measureText(txt).width + 10; g.fillStyle = bg; this._rr(cx - w / 2, cy - 9, w, 18, 9); g.fill();
      g.fillStyle = fg; g.textAlign = "center"; g.textBaseline = "middle"; g.fillText(txt, cx, cy + 0.5);
    }
    _tag(txt, rx, by) {  // small label anchored at its bottom-right corner (block scans)
      const g = this.ctx; g.font = "700 9px 'JetBrains Mono', monospace";
      const w = g.measureText(txt).width + 8; g.fillStyle = "rgba(34,211,238,0.92)"; this._rr(rx - w, by - 13, w, 13, 3); g.fill();
      g.fillStyle = "#04202a"; g.textAlign = "center"; g.textBaseline = "middle"; g.fillText(txt, rx - w / 2, by - 6);
    }
    _rr(x, y, w, h, r) { const g = this.ctx; g.beginPath(); g.moveTo(x + r, y); g.arcTo(x + w, y, x + w, y + h, r); g.arcTo(x + w, y + h, x, y + h, r); g.arcTo(x, y + h, x, y, r); g.arcTo(x, y, x + w, y, r); g.closePath(); }
    _poly(pts) { const g = this.ctx; g.beginPath(); pts.forEach(([x, y], i) => (i ? g.lineTo(x, y) : g.moveTo(x, y))); g.stroke(); }
  }

  MapView.cellName = cellName;
  MapView.heatRGB = heatRGB;
  MapView.HEAT_MAX = HEAT_MAX;
  window.MapView = MapView;
})();
