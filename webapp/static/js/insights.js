/* Insights: the numeric panels around the maps. All read the same frames the maps draw.
 *   chart       share of people found vs. battery used: this photo (solid) vs. the mean of the 101 test photos (dashed)
 *   scoreboard  per strategy at the current step: found, test mean, first find, looks, false alarms, misses, battery
 *   context     test-set share found per strategy (bars), this photo's result (tick), oracle upper bound
 *   photoStats  how the two deep models did on this photo (overview AUC, detector confusion over 48 cells)
 *   camera      what the focused drone saw at its last low look: the cell crop, detector probability, outcome
 */
(function () {
  const NICE = { lawnmower: "Lawnmower", "greedy-posterior": "Greedy by belief", "scan-greedy": "Greedy with scans", PPO: "PPO agent",
                 "distilled+PPO": "Planner copy plus PPO", "PPO-scan": "PPO with scans", you: "You" };
  const nice = (n) => NICE[n] || n;
  const pct = (x, d = 0) => (x == null || isNaN(x) ? "–" : `${(100 * x).toFixed(d)}%`);
  const f3 = (x) => (x == null ? "–" : x.toFixed(3).replace(/^0/, ""));
  const cellName = (a, C) => window.MapView.cellName(a, C);
  const at = (p, k) => p.frames[Math.min(k, p.frames.length - 1)];

  function stats(p, k, ctx) {
    const fr = at(p, k), n = ctx.grid.rows * ctx.grid.cols;
    const looks = fr.path.filter((a) => a < n).length;
    const hit = new Set(fr.hit);
    const fa = fr.fired.filter((a) => !hit.has(a)).length;
    let first = null;
    for (let s = 0; s < Math.min(k + 1, p.frames.length); s++) if (p.frames[s].n_found > 0) { first = s; break; }
    let missed = null;
    if (ctx.cells && ctx.world !== "a3" && !ctx.upload) {
      const pc = new Set(ctx.cells.people_cells), fired = new Set(fr.fired);
      missed = fr.visited.filter((a) => pc.has(a) && !fired.has(a)).length;
    }
    const det = ctx.upload ? fr.path.filter((a) => a < n && ctx.cells.fires.includes(a)).length : null;
    return { fr, looks, fa, first, missed, det, scans: (fr.scanned || []).length,
             used: (ctx.battery0 - fr.battery) / ctx.battery0, found: fr.n_found, done: k >= p.frames.length - 1 };
  }

  // ---- chart: interactive, persistent (hover survives playback) -----------------------------------
  /* Share of people found (uploads: share of detector hits reached) vs. battery used.
   * Solid stepped line = this photo up to the current step; dashed = mean of the test photos.
   * Crosshair snaps to battery used and one tooltip lists every visible series; click jumps the
   * timeline to the moment the focused drone had used that much battery; legend buttons toggle series. */
  const SVGNS = "http://www.w3.org/2000/svg";
  const svgEl = (tag, attrs = {}, parent) => {
    const e = document.createElementNS(SVGNS, tag);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    if (parent) parent.appendChild(e);
    return e;
  };
  const hidden = new Set();  // series names switched off in the legend (kept across missions)

  class Chart {
    constructor(el) {
      this.el = el;
      this.W = 540; this.H = 262; this.L = 44; this.R = 104; this.T = 14; this.B = 34;
      this.iw = this.W - this.L - this.R; this.ih = this.H - this.T - this.B;
      el.innerHTML = "";
      this.svg = svgEl("svg", { viewBox: `0 0 ${this.W} ${this.H}`, class: "w-full h-auto chart" }, el);
      this.gAxes = svgEl("g", {}, this.svg); this.gRef = svgEl("g", {}, this.svg); this.gNow = svgEl("g", {}, this.svg);
      this.gLab = svgEl("g", {}, this.svg); this.gX = svgEl("g", { visibility: "hidden" }, this.svg);
      this.hair = svgEl("line", { y1: this.T, y2: this.T + this.ih, stroke: "rgba(255,255,255,0.55)", "stroke-width": 1 }, this.gX);
      this.hit = svgEl("rect", { x: this.L, y: this.T, width: this.iw, height: this.ih, fill: "transparent", tabindex: 0, class: "chart-hit",
                                  "aria-label": "chart: arrow keys move the crosshair, Enter jumps the timeline" }, this.svg);
      this.legend = document.createElement("div"); this.legend.className = "flex flex-wrap items-center gap-1.5 text-[11px] mt-1"; el.appendChild(this.legend);
      this.u = null;
      this.hit.addEventListener("pointermove", (e) => this._move(this._u(e), e));
      this.hit.addEventListener("pointerleave", () => this._hide());
      this.hit.addEventListener("click", (e) => this._seek(this._u(e)));
      this.hit.addEventListener("focus", () => this._move(this.u ?? 0.5));
      this.hit.addEventListener("blur", () => this._hide());
      this.hit.addEventListener("keydown", (e) => {
        if (e.key === "ArrowRight" || e.key === "ArrowLeft") { e.preventDefault(); e.stopPropagation(); this._move(Math.max(0, Math.min(1, (this.u ?? 0.5) + (e.key === "ArrowRight" ? 0.025 : -0.025)))); }
        if (e.key === "Enter") this._seek(this.u ?? 0.5);
      });
    }
    X(u) { return this.L + u * this.iw; }
    Y(v) { return this.T + (1 - v) * this.ih; }
    _u(e) { const r = this.svg.getBoundingClientRect(); return Math.max(0, Math.min(1, (((e.clientX - r.left) / r.width) * this.W - this.L) / this.iw)); }

    setData(ctx) {
      this.ctx = ctx; this.k = 0;
      const nFires = ctx.upload ? ctx.cells.fires.length : 0, fires = ctx.upload ? new Set(ctx.cells.fires) : null;
      this.val = (f) => (ctx.upload ? (nFires ? f.path.filter((a) => fires.has(a)).length / nFires : 0) : ctx.nPeople ? f.n_found / ctx.nPeople : 0);
      this.used = (f) => (ctx.battery0 - f.battery) / ctx.battery0;
      // widen the right margin so the longest line label fits (10.5px Inter is about 5.9px per character)
      this.R = Math.max(104, 24 + Math.ceil(Math.max(...ctx.panels.map((p) => nice(p.name).length)) * 5.9));
      this.W = this.L + this.iw + this.R; this.svg.setAttribute("viewBox", `0 0 ${this.W} ${this.H}`);
      // axes
      const g = this.gAxes; g.innerHTML = "";
      for (const v of [0, 0.25, 0.5, 0.75, 1]) {
        svgEl("line", { x1: this.L, x2: this.L + this.iw, y1: this.Y(v), y2: this.Y(v), stroke: `rgba(255,255,255,${v ? 0.07 : 0.25})` }, g);
        svgEl("text", { x: this.L - 6, y: this.Y(v) + 4, "text-anchor": "end", class: "ax" }, g).textContent = `${v * 100}%`;
      }
      for (const u of [0, 0.25, 0.5, 0.75, 1]) svgEl("text", { x: this.X(u), y: this.H - this.B + 16, "text-anchor": "middle", class: "ax" }, g).textContent = `${u * 100}%`;
      svgEl("text", { x: this.L + this.iw / 2, y: this.H - 3, "text-anchor": "middle", class: "ax" }, g).textContent = "battery used";
      svgEl("text", { transform: `translate(11 ${this.T + this.ih / 2}) rotate(-90)`, "text-anchor": "middle", class: "ax" }, g).textContent = ctx.upload ? "detector hits reached" : "people found";
      this._legend(); this._drawRef(); this.update(0);
    }

    _legend() {
      const ctx = this.ctx; this.legend.innerHTML = "";
      ctx.panels.forEach((p) => {
        const b = document.createElement("button");
        b.className = `lgbtn ${hidden.has(p.name) ? "off" : ""}`; b.type = "button"; b.setAttribute("aria-pressed", String(!hidden.has(p.name)));
        const key = document.createElement("span"); key.className = "lkey"; key.style.background = p.color;
        b.append(key, document.createTextNode(nice(p.name)));
        b.title = "Show or hide this strategy";
        b.onclick = () => { hidden.has(p.name) ? hidden.delete(p.name) : hidden.add(p.name); this._legend(); this._drawRef(); this.update(this.k); };
        this.legend.appendChild(b);
      });
      const note = document.createElement("span"); note.className = "ml-auto text-slate-500";
      note.textContent = `Solid line is this photo.${ctx.ref ? ` Dashed line is the mean of ${ctx.ref.n} test photos.` : ""} Click the chart to jump there.`;
      this.legend.appendChild(note);
    }

    _drawRef() {
      const ctx = this.ctx, ref = ctx.ref; this.gRef.innerHTML = "";
      if (!ref) return;
      ctx.panels.forEach((p) => {
        const r = ref.curves[p.name]; if (!r || hidden.has(p.name)) return;
        const pts = r.y.map((v, i) => `${this.X(ref.grid[i]).toFixed(1)},${this.Y(v).toFixed(1)}`).join(" ");
        svgEl("polyline", { points: pts, fill: "none", stroke: p.color, "stroke-width": 1.6, "stroke-dasharray": "5 4", opacity: 0.8 }, this.gRef);
      });
    }

    /* this photo's value at battery-used u, using only frames up to the current step (stepped line) */
    _photoAt(p, u) {
      const m = Math.min(this.k, p.frames.length - 1);
      let v = null;
      for (let i = 0; i <= m; i++) { if (this.used(p.frames[i]) <= u + 1e-9) v = this.val(p.frames[i]); else break; }
      return v;
    }
    _refAt(p, u) {
      const ref = this.ctx.ref, r = ref && ref.curves[p.name]; if (!r) return null;
      const gx = ref.grid, j = Math.min(gx.length - 2, Math.floor(u * (gx.length - 1)));
      const t = (u - gx[j]) / (gx[j + 1] - gx[j]);
      return r.y[j] + (r.y[j + 1] - r.y[j]) * t;
    }

    update(k) {
      if (!this.ctx) return;
      this.k = k; const ctx = this.ctx; this.gNow.innerHTML = ""; this.gLab.innerHTML = "";
      const labels = [];
      ctx.panels.forEach((p) => {
        if (hidden.has(p.name)) return;
        const m = Math.min(k, p.frames.length - 1);
        let d = "";
        for (let i = 0; i <= m; i++) {
          const f = p.frames[i], x = this.X(this.used(f)), y = this.Y(this.val(f));
          d += i === 0 ? `M${x},${y}` : `L${x},${this.Y(this.val(p.frames[i - 1]))}L${x},${y}`;
        }
        svgEl("path", { d, fill: "none", stroke: p.color, "stroke-width": 2.4, "stroke-linejoin": "round" }, this.gNow);
        const f = p.frames[m];
        svgEl("circle", { cx: this.X(this.used(f)), cy: this.Y(this.val(f)), r: 4.5, fill: p.color, stroke: "#121a2e", "stroke-width": 2 }, this.gNow);
        // direct label at the right edge: at the test-mean end if known, else at this photo's value
        const endV = ctx.ref && ctx.ref.curves[p.name] ? ctx.ref.curves[p.name].y.at(-1) : this.val(f);
        labels.push({ y: this.Y(endV), name: nice(p.name), color: p.color });
      });
      labels.sort((a, b) => a.y - b.y);
      for (let i = 1; i < labels.length; i++) labels[i].y = Math.max(labels[i].y, labels[i - 1].y + 13);  // no overlaps
      labels.forEach((l) => {
        svgEl("line", { x1: this.L + this.iw + 4, x2: this.L + this.iw + 14, y1: l.y, y2: l.y, stroke: l.color, "stroke-width": 2 }, this.gLab);
        svgEl("text", { x: this.L + this.iw + 18, y: l.y + 3.5, class: "dlab" }, this.gLab).textContent = l.name;
      });
      if (this.u != null && this.gX.getAttribute("visibility") === "visible") this._move(this.u);
    }

    _move(u, e) {
      if (!this.ctx) return;
      this.u = u; const ctx = this.ctx, x = this.X(u);
      this.gX.setAttribute("visibility", "visible"); this.hair.setAttribute("x1", x); this.hair.setAttribute("x2", x);
      [...this.gX.querySelectorAll("circle")].forEach((c) => c.remove());
      const rows = [];
      ctx.panels.forEach((p) => {
        if (hidden.has(p.name)) return;
        const v = this._photoAt(p, u), r = this._refAt(p, u);
        if (v != null) svgEl("circle", { cx: x, cy: this.Y(v), r: 4, fill: p.color, stroke: "#fff", "stroke-width": 1.5 }, this.gX);
        if (r != null) svgEl("circle", { cx: x, cy: this.Y(r), r: 3, fill: "#121a2e", stroke: p.color, "stroke-width": 1.5 }, this.gX);
        rows.push({ p, v, r });
      });
      // tooltip: values lead, names follow; line keys
      const t = document.getElementById("tip"); t.innerHTML = "";
      const head = document.createElement("div"); head.className = "text-slate-400 mb-1"; head.textContent = `battery used ${Math.round(100 * u)}%`; t.appendChild(head);
      rows.forEach(({ p, v, r }) => {
        const row = document.createElement("div"); row.className = "flex items-center gap-2 py-0.5";
        const key = document.createElement("span"); key.className = "tkey"; key.style.background = p.color;
        const val = document.createElement("b"); val.className = "font-mono text-white"; val.textContent = v == null ? "not yet" : pct(v);
        const name = document.createElement("span"); name.className = "text-slate-400"; name.textContent = nice(p.name);
        row.append(key, val, name);
        if (r != null) { const m = document.createElement("span"); m.className = "ml-auto pl-3 text-slate-500 font-mono"; m.textContent = `mean ${pct(r)}`; row.appendChild(m); }
        t.appendChild(row);
      });
      const foot = document.createElement("div"); foot.className = "text-slate-500 mt-1"; foot.textContent = "click: jump the timeline here"; t.appendChild(foot);
      t.classList.remove("hidden");
      const r = this.svg.getBoundingClientRect(), px = r.left + (x / this.W) * r.width;
      const top = e ? e.clientY : r.top + r.height / 3;
      t.style.left = `${Math.min(window.innerWidth - t.offsetWidth - 8, px + 14)}px`; t.style.top = `${Math.min(window.innerHeight - t.offsetHeight - 8, top + 12)}px`;
    }
    _hide() { this.gX.setAttribute("visibility", "hidden"); document.getElementById("tip").classList.add("hidden"); }
    _seek(u) {
      const ctx = this.ctx; if (!ctx || !ctx.onSeek) return;
      const p = ctx.panels[ctx.focus] || ctx.panels[0];
      let s = p.frames.findIndex((f) => this.used(f) >= u - 1e-9);
      if (s < 0) s = p.frames.length - 1;
      ctx.onSeek(s);
    }
  }

  /* one plain sentence per strategy: what it achieved so far and when */
  function summary(ctx, k) {
    if (ctx.upload) {
      return `<ul class="summary">${ctx.panels.map((p) => { const s = stats(p, k, ctx);
        return `<li><span class="sw" style="background:${p.color}"></span><span><b>${nice(p.name)}</b> looked at ${s.looks} cells and saw ${s.det} of the ${ctx.cells.fires.length} detector hits, using ${pct(s.used)} of the battery.</span></li>`; }).join("")}</ul>`;
    }
    if (!ctx.nPeople) return "";
    return `<ul class="summary">${ctx.panels.map((p) => {
      const s = stats(p, k, ctx), m = Math.min(k, p.frames.length - 1);
      let lastGain = null;
      for (let i = 1; i <= m; i++) if (p.frames[i].n_found > p.frames[i - 1].n_found) lastGain = i;
      const usedAt = lastGain == null ? null : (ctx.battery0 - p.frames[lastGain].battery) / ctx.battery0;
      const txt = s.found === 0 ? `has found nobody yet after ${s.looks} look${s.looks === 1 ? "" : "s"} and ${pct(s.used)} of the battery`
        : `found ${s.found} of ${ctx.nPeople} in ${s.looks} look${s.looks === 1 ? "" : "s"}. The last find came at step ${lastGain} with ${pct(usedAt)} of the battery used`;
      const extra = [s.fa ? `${s.fa} false alarm${s.fa > 1 ? "s" : ""}` : "", s.missed ? `${s.missed} person cell${s.missed > 1 ? "s" : ""} missed by the detector` : ""].filter(Boolean).join(" and ");
      return `<li><span class="sw" style="background:${p.color}"></span><span><b>${nice(p.name)}</b> ${txt}.${extra ? ` ${extra[0].toUpperCase()}${extra.slice(1)}.` : ""}</span></li>`;
    }).join("")}</ul>`;
  }

  // ---- scoreboard -------------------------------------------------------------------------------
  function scoreboard(el, ctx, k) {
    const rows = ctx.panels.map((p, i) => {
      const s = stats(p, k, ctx), r = ctx.ref && ctx.ref.curves[p.name];
      const main = ctx.upload ? `<b class="text-amber-300">${s.det}</b> <span class="text-slate-500">hits</span>`
        : `<b class="text-emerald-300">${s.found}</b><span class="text-slate-500"> of ${ctx.nPeople}</span> <span class="text-slate-400">(${pct(ctx.nPeople ? s.found / ctx.nPeople : NaN)})</span>`;
      return `<tr class="${i === ctx.focus ? "row-on" : ""}" data-i="${i}" style="--c:${p.color}">
        <td><span class="flex items-center gap-2"><span class="sw" style="background:${p.color}"></span>${nice(p.name)}</span></td>
        <td class="text-right">${main}</td>
        ${ctx.upload ? "" : `<td class="text-right text-slate-300">${r ? pct(r.share, 1) : "–"}</td>`}
        ${ctx.upload ? "" : `<td class="text-right">${s.first == null ? "–" : `step ${s.first}`}</td>`}
        <td class="text-right">${s.looks}${s.scans ? `<span class="text-cyan-300 text-[11px]"> +${s.scans}&nbsp;scans</span>` : ""}</td>
        ${ctx.upload ? "" : `<td class="text-right ${s.fa ? "text-rose-300" : ""}">${s.fa}</td>`}
        ${ctx.upload || ctx.world === "a3" ? "" : `<td class="text-right ${s.missed ? "text-amber-300" : ""}">${s.missed ?? "–"}</td>`}
        <td class="text-right"><div class="flex items-center justify-end gap-2"><div class="bar w-10"><i style="width:${(100 * s.used).toFixed(0)}%;background:${p.color}"></i></div>${pct(s.used)}</div></td>
      </tr>`;
    }).join("");
    const head = `<tr><th class="text-left">Strategy</th><th class="text-right">${ctx.upload ? "Detections" : "Found"}</th>
      ${ctx.upload ? "" : `<th class="text-right" title="Mean share found on all test photos with the same world and battery">Test mean</th>`}
      ${ctx.upload ? "" : `<th class="text-right" title="Step of the first person found">First find</th>`}
      <th class="text-right" title="Cells the detector looked at">Looks</th>
      ${ctx.upload ? "" : `<th class="text-right" title="Detector fired on a cell with nobody in it">False alarms</th>`}
      ${ctx.upload || ctx.world === "a3" ? "" : `<th class="text-right" title="Looked at a cell with a person but the detector stayed silent">Missed</th>`}
      <th class="text-right">Battery</th></tr>`;
    el.innerHTML = `<table class="score">${head}${rows}</table>`;
    el.querySelectorAll("tr[data-i]").forEach((tr) => (tr.onclick = () => ctx.onFocus && ctx.onFocus(+tr.dataset.i)));
  }

  // ---- test-set context -------------------------------------------------------------------------
  function context(el, ctx) {
    if (!ctx.ref) { el.innerHTML = `<p class="hint">No test set reference for this view.</p>`; return; }
    const items = ctx.panels.map((p) => ({ name: nice(p.name), color: p.color, ref: ctx.ref.curves[p.name]?.share,
      photo: ctx.nPeople ? p.frames[p.frames.length - 1].n_found / ctx.nPeople : null }));
    if (ctx.ref.oracle != null) items.push({ name: "Perfect search", color: "#94a3b8", ref: ctx.ref.oracle, photo: null, oracle: true });
    // label column sized to the longest strategy name (11.5px Inter is about 6.4px per character)
    const rowH = 36, R = 46, iw = 154, L = Math.max(100, Math.ceil(Math.max(...items.map((it) => it.name.length)) * 6.4) + 12), W = L + iw + R;
    const H = items.length * rowH + 26;
    let s = `<svg viewBox="0 0 ${W} ${H}" class="w-full h-auto" style="max-width:${Math.round(W * 1.47)}px">`;
    items.forEach((it, i) => {
      const y = 8 + i * rowH;
      s += `<g class="barrow" data-i="${i}"><rect x="0" y="${y - 4}" width="${W}" height="${rowH}" fill="transparent"/>`;
      s += `<text x="${L - 8}" y="${y + 15}" text-anchor="end" class="lab">${it.name}</text>`;
      s += `<rect x="${L}" y="${y + 4}" width="${iw}" height="16" rx="4" fill="rgba(255,255,255,0.05)"/>`;
      if (it.ref != null) {
        s += `<rect x="${L}" y="${y + 4}" width="${iw * it.ref}" height="16" rx="4" fill="${it.color}" opacity="${it.oracle ? 0.35 : 0.75}"/>`;
        s += `<text x="${L + iw + 4}" y="${y + 16}" class="val2">${(100 * it.ref).toFixed(1)}%</text>`;
      }
      if (it.photo != null) s += `<path d="M${L + iw * it.photo},${y} l-5,-6 h10 z" fill="#fff"/><line x1="${L + iw * it.photo}" x2="${L + iw * it.photo}" y1="${y}" y2="${y + 24}" stroke="#fff" stroke-width="2"/>`;
      s += `</g>`;
    });
    s += `</svg>`;
    el.innerHTML = s + `<p class="hint mt-1">Bars show the mean share of people found on all ${ctx.ref.n} test photos in the ${ctx.ref.label}. The white marker is this photo.${ctx.ref.oracle != null ? " Perfect search knows where people are, so it is the ceiling for this battery." : ""}</p>`;
    el.querySelectorAll(".barrow").forEach((g) => {
      const it = items[+g.dataset.i];
      const rows = [["Test mean", it.ref == null ? "no test number" : `${(100 * it.ref).toFixed(1)}%`]];
      if (it.photo != null) rows.push(["This photo", pct(it.photo)]);
      const sub = it.oracle ? "Knows where people are" : `${ctx.ref.n} test photos, ${ctx.ref.label}`;
      g.addEventListener("pointermove", (e) => showTip(e, it.name, rows, sub, it.color));
      g.addEventListener("pointerleave", hideTip);
    });
  }

  /* shared tooltip (#tip): values strong, names muted, built with textContent */
  function showTip(e, title, rows, foot, color) {
    const t = document.getElementById("tip"); t.innerHTML = "";
    const h = document.createElement("div"); h.className = "flex items-center gap-2 font-semibold text-white mb-1";
    if (color) { const k = document.createElement("span"); k.className = "tkey"; k.style.background = color; h.appendChild(k); }
    h.appendChild(document.createTextNode(title)); t.appendChild(h);
    rows.forEach(([l, v]) => {
      const r = document.createElement("div"); r.className = "flex justify-between gap-4";
      const a = document.createElement("span"); a.className = "text-slate-400"; a.textContent = l;
      const b = document.createElement("b"); b.className = "font-mono text-white"; b.textContent = v;
      r.append(a, b); t.appendChild(r);
    });
    if (foot) { const f = document.createElement("div"); f.className = "text-slate-500 mt-1"; f.textContent = foot; t.appendChild(f); }
    t.classList.remove("hidden");
    t.style.left = `${Math.min(window.innerWidth - t.offsetWidth - 8, e.clientX + 14)}px`;
    t.style.top = `${Math.min(window.innerHeight - t.offsetHeight - 8, e.clientY + 14)}px`;
  }
  function hideTip() { document.getElementById("tip").classList.add("hidden"); }

  // ---- this photo: model quality ---------------------------------------------------------------
  function photoStats(el, ctx) {
    const c = ctx.cells, m = ctx.metrics?.models || {};
    if (ctx.upload) {
      const top = c.prior.map((p, a) => [a, p, c.detector[a]]).sort((x, y) => y[1] - x[1]).slice(0, 6);
      el.innerHTML = `<div class="grid grid-cols-3 gap-2 text-center">
          ${tile(c.fires.length, "detector hits", "of 48 cells")}
          ${tile(f3(Math.max(...c.prior)), "highest prior", "overview model")}
          ${tile(`${ctx.seconds ? (ctx.seconds.overview + ctx.seconds.detector).toFixed(1) : "–"} s`, "to analyse", ctx.full ? "full ensemble" : "quick mode")}</div>
        <table class="score mt-3"><tr><th class="text-left">Top cells by prior</th><th class="text-right">Prior</th><th class="text-right">Detector</th></tr>
        ${top.map(([a, p, d]) => `<tr class="linkrow" data-a="${a}"><td>${cellName(a, ctx.grid.cols)}</td><td class="text-right">${f3(p)}</td><td class="text-right ${c.fires.includes(a) ? "text-amber-300 font-semibold" : ""}">${f3(d)}</td></tr>`).join("")}</table>`;
      el.querySelectorAll(".linkrow").forEach((r) => { r.onmouseenter = () => ctx.onHover && ctx.onHover(+r.dataset.a); r.onmouseleave = () => ctx.onHover && ctx.onHover(-1); });
      return;
    }
    const st = c.stats, tov = m.overview?.test_full, tdet = m.detector?.test_full;
    const rec = st.det_tp + st.det_fn ? st.det_tp / (st.det_tp + st.det_fn) : null;
    const fpr = st.det_fp + st.det_tn ? st.det_fp / (st.det_fp + st.det_tn) : null;
    el.innerHTML = `
      <div class="grid grid-cols-3 gap-2 text-center">
        ${tile(c.n_people, "people", `in ${st.people_cells} cell${st.people_cells === 1 ? "" : "s"}`)}
        ${tile(f3(st.overview_auc), "overview AUC", `test mean ${f3(tov?.within_image_roc_auc)}`)}
        ${tile(`${st.people_cells_in_top8} of ${st.people_cells}`, "in the top 8", "cells by prior")}
      </div>
      <div class="mt-3 text-xs text-slate-400">If the detector looked at all 48 cells</div>
      <div class="grid grid-cols-[1fr_1fr_1.2fr] gap-2 mt-1.5 items-stretch">
        <div class="cm tp" data-set="tp"><b>${st.det_tp}</b><span>found</span></div>
        <div class="cm fp" data-set="fp"><b>${st.det_fp}</b><span>false alarms</span></div>
        <div class="row-span-2 text-xs space-y-1.5 pl-1 self-center">
          <div>recall <b class="text-slate-100">${pct(rec)}</b> <span class="text-slate-500">(test ${pct(tdet?.recall)})</span></div>
          <div>false alarm rate <b class="text-slate-100">${pct(fpr, 1)}</b> <span class="text-slate-500">(test ${pct(tdet?.fpr, 1)})</span></div>
          <div>detector AUC <b class="text-slate-100">${f3(st.detector_auc)}</b> <span class="text-slate-500">(test ${f3(tdet?.roc_auc)})</span></div>
        </div>
        <div class="cm fn" data-set="fn"><b>${st.det_fn}</b><span>missed</span></div>
        <div class="cm tn" data-set="tn"><b>${st.det_tn}</b><span>empty and silent</span></div>
      </div>
      <p class="hint mt-2">Hover a box to see those cells on the maps.</p>`;
    const fires = new Set(c.fires), people = new Set(c.people_cells), all = [...Array(c.prior.length).keys()];
    const sets = { tp: all.filter((a) => fires.has(a) && people.has(a)), fp: all.filter((a) => fires.has(a) && !people.has(a)),
                   fn: all.filter((a) => !fires.has(a) && people.has(a)), tn: all.filter((a) => !fires.has(a) && !people.has(a)) };
    const colors = { tp: "#2ee88a", fp: "#ff4d4d", fn: "#fbbf24", tn: "#94a3b8" };
    el.querySelectorAll(".cm[data-set]").forEach((d) => {
      const k = d.dataset.set;
      d.onmouseenter = () => ctx.onHighlight && ctx.onHighlight(sets[k], colors[k]);
      d.onmouseleave = () => ctx.onHighlight && ctx.onHighlight(null);
    });
  }
  const tile = (v, label, sub) => `<div class="tile"><div class="text-lg font-bold text-white font-mono">${v}</div><div class="text-[11px] text-slate-300">${label}</div><div class="text-[10px] text-slate-500">${sub}</div></div>`;

  // ---- drone camera -----------------------------------------------------------------------------
  /* The camera keeps its own place in the drone's looks, separate from the timeline. The slider and
     the thumbnails choose which look it shows; at the right end it follows the latest look again. */
  function camera(cv, strip, cap, ctx, k) {
    const p = ctx.panels[ctx.focus], n = ctx.grid.rows * ctx.grid.cols, C = ctx.grid.cols, R = ctx.grid.rows;
    const looks = [];
    if (p) at(p, k).path.forEach((b, i) => { if (b < n) looks.push({ a: b, step: i + 1 }); });
    const who = `${ctx.id}|${ctx.focus}`;
    if (cv._who !== who) { cv._who = who; cv._follow = true; cv._sel = null; }
    let sel = looks.length - 1;
    if (!cv._follow && cv._sel != null) { const j = looks.findIndex((l) => l.step === cv._sel); if (j >= 0) sel = j; else cv._follow = true; }
    const look = looks.length ? looks[sel] : null;
    const key = `${who}|${look ? look.step : -1}|${looks.length}|${ctx.img && ctx.img.complete}`;
    if (cv._key === key) return; cv._key = key;
    const pick = (j) => { cv._follow = j === looks.length - 1; cv._sel = looks[j].step; camera(cv, strip, cap, ctx, k); };
    const dpr = Math.min(window.devicePixelRatio || 1, 2), W = cv.clientWidth, H = cv.clientHeight;
    cv.width = W * dpr; cv.height = H * dpr;
    const g = cv.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.fillStyle = "#070b16"; g.fillRect(0, 0, W, H);
    const img = ctx.img;
    const drawCell = (gg, a, x, y, w, h) => {
      if (!img || !img.naturalWidth) return;
      const iw = img.naturalWidth / C, ih = img.naturalHeight / R;
      gg.imageSmoothingQuality = "high"; gg.drawImage(img, (a % C) * iw, Math.floor(a / C) * ih, iw, ih, x, y, w, h);
    };
    if (!look) {
      g.fillStyle = "#64748b"; g.font = "500 13px Inter, sans-serif"; g.textAlign = "center"; g.fillText("The drone has not looked at a cell yet", W / 2, H / 2);
      cap.innerHTML = ""; strip.innerHTML = "";
      const w0 = document.getElementById("camRangeWrap"); if (w0) w0.classList.add("hidden");
      return;
    }
    const a = look.a, fr = at(p, look.step), prev = at(p, look.step - 1);
    drawCell(g, a, 0, 0, W, H);
    // viewfinder
    const L = 22; g.strokeStyle = "rgba(255,255,255,0.85)"; g.lineWidth = 2; g.beginPath();
    [[10, 10, 1, 1], [W - 10, 10, -1, 1], [10, H - 10, 1, -1], [W - 10, H - 10, -1, -1]].forEach(([x, y, dx, dy]) => { g.moveTo(x + dx * L, y); g.lineTo(x, y); g.lineTo(x, y + dy * L); });
    g.stroke();
    g.strokeStyle = "rgba(255,255,255,0.35)"; g.lineWidth = 1; g.beginPath(); g.moveTo(W / 2 - 10, H / 2); g.lineTo(W / 2 + 10, H / 2); g.moveTo(W / 2, H / 2 - 10); g.lineTo(W / 2, H / 2 + 10); g.stroke();
    const camTxt = `${nice(p.name).toUpperCase()}   CELL ${cellName(a, C)}   STEP ${look.step}`;
    g.font = "600 11px 'JetBrains Mono', monospace"; g.textAlign = "left";
    g.fillStyle = "rgba(0,0,0,0.6)"; g.fillRect(14, 16, g.measureText(camTxt).width + 14, 20);
    g.fillStyle = "#fff"; g.fillText(camTxt, 21, 30);
    const fired = fr.fired.includes(a), hit = fr.hit.includes(a);
    let label, col;
    if (ctx.upload) [label, col] = fired ? ["DETECTOR FIRES", "#ffa133"] : ["NOTHING DETECTED", "#94a3b8"];
    else if (hit) [label, col] = ["PERSON FOUND", "#2ee88a"];
    else if (fired) [label, col] = ["FALSE ALARM", "#ff4d4d"];
    else [label, col] = ["NOTHING DETECTED", "#94a3b8"];
    g.fillStyle = col; g.fillRect(0, H - 30, W, 30);
    g.fillStyle = "#06101c"; g.font = "800 13px Inter, sans-serif"; g.textAlign = "center"; g.fillText(label, W / 2, H - 10);
    const detP = ctx.cells && ctx.world !== "a3" ? ctx.cells.detector[a] : null;
    cap.innerHTML = `<div class="grid grid-cols-3 gap-2 text-center">
      ${tile(f3(prev.belief[a]), "belief before", "chance of a person")}
      ${tile(detP == null ? (fired ? "fires" : "silent") : f3(detP), "detector", detP == null ? "live outcome" : fired ? "above threshold" : "below threshold")}
      ${tile(f3(fr.belief[a]), "belief after", "Bayes update")}</div>`;
    // strip: 8 looks in flight order around the one shown; click one to show it (the timeline stays put)
    const N = 8, start = Math.min(Math.max(0, sel - N + 1 + (cv._follow ? 0 : 3)), Math.max(0, looks.length - N));
    strip.innerHTML = "";
    looks.slice(start, start + N).forEach((l, j) => {
      const b = l.a, s = l.step;
      const c = document.createElement("canvas"); c.width = 96; c.height = 72; c.className = "thumb";
      const f2 = at(p, s), h2 = f2.hit.includes(b), fi = f2.fired.includes(b);
      c.style.borderColor = ctx.upload ? (fi ? "#ffa133" : "rgba(255,255,255,.15)") : h2 ? "#2ee88a" : fi ? "#ff4d4d" : "rgba(255,255,255,.15)";
      if (s === look.step) c.style.outline = "2px solid #f8fafc";
      c.title = `Step ${s}, cell ${cellName(b, C)}. Click to show it.`;
      c.onclick = () => pick(start + j);
      drawCell(c.getContext("2d"), b, 0, 0, 96, 72);
      strip.appendChild(c);
    });
    const wrap = document.getElementById("camRangeWrap"), range = document.getElementById("camRange"), lab = document.getElementById("camRangeLab");
    if (wrap && range) {
      wrap.classList.toggle("hidden", looks.length < 2);
      range.max = looks.length - 1; range.value = sel;
      range.oninput = () => pick(+range.value);
    }
    if (lab) lab.textContent = `Look ${sel + 1} of ${looks.length}${cv._follow ? ", latest" : ""}`;
    const sub = document.getElementById("camSub");
    if (sub) sub.textContent = cv._follow ? "Last look of the highlighted drone" : "Look you picked. Slide right for the latest";
  }

  // ---- upload: gallery of detector hits ---------------------------------------------------------
  function hits(el, ctx) {
    const c = ctx.cells, C = ctx.grid.cols, R = ctx.grid.rows, img = ctx.img;
    const list = c.fires.map((a) => [a, c.detector[a]]).sort((x, y) => y[1] - x[1]);
    if (!list.length) { el.innerHTML = `<p class="hint">The detector fired on no cell of this photo.</p>`; return; }
    el.innerHTML = `<div class="grid grid-cols-3 sm:grid-cols-4 gap-2">${list.map(([a, p]) => `<figure class="hitfig" data-a="${a}"><canvas width="160" height="120"></canvas>
      <figcaption><span>${cellName(a, C)}</span><b>p ${f3(p)}</b></figcaption></figure>`).join("")}</div>
      <p class="hint mt-2">Cells where the detector fires, most likely first. Hover a crop to find it on the maps.</p>`;
    el.querySelectorAll(".hitfig").forEach((f) => {
      const a = +f.dataset.a, cv = f.querySelector("canvas"), g = cv.getContext("2d");
      const draw = () => { if (!img.naturalWidth) return; const iw = img.naturalWidth / C, ih = img.naturalHeight / R; g.drawImage(img, (a % C) * iw, Math.floor(a / C) * ih, iw, ih, 0, 0, 160, 120); };
      img.complete ? draw() : img.addEventListener("load", draw, { once: true });
      f.onmouseenter = () => ctx.onHover && ctx.onHover(a); f.onmouseleave = () => ctx.onHover && ctx.onHover(-1);
    });
  }

  window.Insights = { Chart, summary, showTip, hideTip, scoreboard, context, photoStats, camera, hits, stats, nice, pct, f3 };
})();
