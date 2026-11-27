/* Interactive SVG charts (no library) for the home and method pages.
   drawLines(host, xs, series, opts) and drawBars(host, groups, series, opts) both return { update(series) }.
   Charts animate in when scrolled into view, show every series' value on hover (mouse, touch or keyboard focus),
   hide and show a series from its legend chip, and tween to new values on update(). */
(function () {
  const NS = "http://www.w3.org/2000/svg";
  const el = (tag, attrs, text) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (text != null) e.textContent = text; return e; };
  const still = window.matchMedia && matchMedia("(prefers-reduced-motion: reduce)").matches;
  const ease = (t) => 1 - Math.pow(1 - t, 3);

  function tween(ms, step, done) {
    if (still || ms <= 0) { step(1); if (done) done(); return; }
    const t0 = performance.now();
    const tick = (now) => { const t = Math.min(1, (now - t0) / ms); step(ease(t)); if (t < 1) requestAnimationFrame(tick); else if (done) done(); };
    requestAnimationFrame(tick);
  }
  const lerp = (a, b, t) => a + (b - a) * t;

  function onVisible(node, fn) {
    if (!("IntersectionObserver" in window)) return fn();
    const io = new IntersectionObserver((es) => { if (es.some((e) => e.isIntersecting)) { io.disconnect(); fn(); } }, { threshold: 0.35 });
    io.observe(node);
  }

  function frame(host, title, series, onToggle) {
    host.innerHTML = "";
    host.classList.add("chart");
    const head = document.createElement("div"); head.className = "chart-head";
    if (title) { const h = document.createElement("div"); h.className = "chart-title"; h.textContent = title; head.appendChild(h); }
    const legend = document.createElement("div"); legend.className = "chart-legend";
    series.forEach((s, i) => {
      const b = document.createElement("button"); b.type = "button"; b.setAttribute("aria-pressed", "true");
      b.innerHTML = `<span class="sw" style="background:${s.color}"></span>${s.name}`;
      b.onclick = () => { const on = b.getAttribute("aria-pressed") !== "true"; b.setAttribute("aria-pressed", String(on)); onToggle(i, on); };
      legend.appendChild(b);
    });
    head.appendChild(legend); host.appendChild(head);
    const tip = document.createElement("div"); tip.className = "chart-tip"; tip.setAttribute("role", "status");
    return { tip, mount: (svg) => { host.appendChild(svg); host.appendChild(tip); } };
  }

  function showTip(host, tip, x, y, title, rows) {
    tip.innerHTML = `<div class="t">${title}</div>` + rows.map((r) => `<div class="r"><span class="sw" style="background:${r.color}"></span><span class="nm">${r.name}</span><b>${r.text}</b></div>`).join("");
    tip.style.opacity = "1";
    const hw = host.clientWidth, tw = tip.offsetWidth;
    tip.style.left = Math.max(4, Math.min(hw - tw - 4, x + 14)) + "px";
    tip.style.top = Math.max(4, y - tip.offsetHeight - 10) + "px";
  }
  const hideTip = (tip) => { tip.style.opacity = "0"; };
  // pixel position of an SVG point inside the host element
  function hostXY(svg, host, x, y) {
    const r = svg.getBoundingClientRect(), h = host.getBoundingClientRect(), vb = svg.viewBox.baseVal;
    return [r.left - h.left + (x / vb.width) * r.width, r.top - h.top + (y / vb.height) * r.height];
  }

  window.drawLines = function (host, xs, series, opts = {}) {
    const W = 560, H = 300, L = 46, R = 16, T = 14, B = 44;
    const fmt = opts.fmt || ((v) => (100 * v).toFixed(1) + " %");
    const xName = opts.xname || "battery";
    let data = series.map((s) => s.ys.slice());
    const vis = series.map(() => true);
    const x = (i) => L + (i / (xs.length - 1)) * (W - L - R);
    const y = (v) => T + (1 - v) * (H - T - B);
    const f = frame(host, opts.title, series, (i, on) => { vis[i] = on; groups[i].style.opacity = on ? "1" : "0"; groups[i].style.pointerEvents = on ? "" : "none"; });
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, width: "100%", role: "img", "aria-label": opts.title || "chart" });
    for (let v = 0; v <= 1.0001; v += 0.25) {
      svg.appendChild(el("line", { x1: L, x2: W - R, y1: y(v), y2: y(v), stroke: "rgba(255,255,255,.08)" }));
      svg.appendChild(el("text", { x: L - 8, y: y(v) + 4, fill: "#64748b", "font-size": 11, "text-anchor": "end" }, Math.round(v * 100) + "%"));
    }
    xs.forEach((v, i) => svg.appendChild(el("text", { x: x(i), y: H - B + 18, fill: "#94a3b8", "font-size": 11, "text-anchor": "middle" }, v)));
    if (opts.xlabel) svg.appendChild(el("text", { x: (L + W - R) / 2, y: H - 6, fill: "#64748b", "font-size": 11, "text-anchor": "middle" }, opts.xlabel));
    const cross = el("line", { y1: T, y2: H - B, stroke: "rgba(255,255,255,.25)", "stroke-dasharray": "3 3", opacity: 0 });
    svg.appendChild(cross);
    const groups = [], paths = [], dots = [];
    series.forEach((s) => {
      const g = el("g", { class: "series" });
      const p = el("path", { fill: "none", stroke: s.color, "stroke-width": 2.5, "stroke-linecap": "round", "stroke-linejoin": "round" });
      g.appendChild(p);
      const ds = xs.map(() => { const c = el("circle", { r: 4, fill: s.color, stroke: "#0b1020", "stroke-width": 1.5 }); g.appendChild(c); return c; });
      svg.appendChild(g); groups.push(g); paths.push(p); dots.push(ds);
    });
    const place = (vals) => vals.forEach((ys, si) => {
      paths[si].setAttribute("d", ys.map((v, i) => `${i ? "L" : "M"}${x(i)},${y(v)}`).join(" "));
      ys.forEach((v, i) => { dots[si][i].setAttribute("cx", x(i)); dots[si][i].setAttribute("cy", y(v)); });
    });
    place(data);
    // hover: snap to the nearest battery, list every visible series there
    const hit = el("rect", { x: L, y: T, width: W - L - R, height: H - T - B, fill: "transparent", tabindex: 0, style: "outline:none;cursor:crosshair" });
    svg.appendChild(hit);
    let focusI = 0;
    const at = (i) => {
      focusI = i;
      cross.setAttribute("x1", x(i)); cross.setAttribute("x2", x(i)); cross.setAttribute("opacity", 1);
      dots.forEach((ds) => ds.forEach((c, k) => c.setAttribute("r", k === i ? 6 : 4)));
      const rows = series.map((s, si) => ({ name: s.name, color: s.color, v: data[si][i], text: fmt(data[si][i]) })).filter((_, si) => vis[si]).sort((a, b) => b.v - a.v);
      const [px, py] = hostXY(svg, host, x(i), y(rows.length ? rows[0].v : 0.5));
      showTip(host, f.tip, px, py, `${xName} ${xs[i]}`, rows);
    };
    const leave = () => { cross.setAttribute("opacity", 0); dots.forEach((ds) => ds.forEach((c) => c.setAttribute("r", 4))); hideTip(f.tip); };
    const nearest = (ev) => {
      const r = svg.getBoundingClientRect(), vx = ((ev.clientX - r.left) / r.width) * W;
      return Math.max(0, Math.min(xs.length - 1, Math.round(((vx - L) / (W - L - R)) * (xs.length - 1))));
    };
    hit.addEventListener("pointermove", (ev) => at(nearest(ev)));
    hit.addEventListener("pointerleave", leave);
    hit.addEventListener("focus", () => at(focusI)); hit.addEventListener("blur", leave);
    hit.addEventListener("keydown", (ev) => { if (ev.key === "ArrowRight") at(Math.min(xs.length - 1, focusI + 1)); if (ev.key === "ArrowLeft") at(Math.max(0, focusI - 1)); });
    f.mount(svg);
    // draw in: lines trace from left to right, dots pop after
    paths.forEach((p) => { const n = p.getTotalLength(); p.style.strokeDasharray = n; p.style.strokeDashoffset = n; });
    dots.flat().forEach((c) => (c.style.opacity = 0));
    onVisible(host, () => tween(900, (t) => {
      paths.forEach((p, si) => { p.style.strokeDashoffset = (1 - t) * p.getTotalLength(); if (t === 1) p.style.strokeDasharray = series[si].dash ? "5 4" : "none"; });
      dots.flat().forEach((c) => (c.style.opacity = t > 0.6 ? (t - 0.6) / 0.4 : 0));
    }));
    return {
      update(next) {
        const from = data.map((ys) => ys.slice()), to = next.map((s) => s.ys.slice());
        tween(500, (t) => { data = from.map((ys, si) => ys.map((v, i) => lerp(v, to[si][i], t))); place(data); });
      },
    };
  };

  window.drawBars = function (host, groups, series, opts = {}) {
    const W = 560, H = 280, L = 46, R = 12, T = 14, B = 40;
    const lo = opts.min ?? 0, hi = opts.max ?? 1;
    const fmt = opts.fmt || ((v) => v.toFixed(3));
    let vals = series.map((s) => s.values.slice());
    const vis = series.map(() => true);
    const y = (v) => T + (1 - (Math.max(lo, Math.min(hi, v)) - lo) / (hi - lo)) * (H - T - B);
    const f = frame(host, opts.title, series, (i, on) => { vis[i] = on; relayout(450); });
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, width: "100%", role: "img", "aria-label": opts.title || "chart" });
    for (let k = 0; k <= 4; k++) {
      const v = lo + (k / 4) * (hi - lo);
      svg.appendChild(el("line", { x1: L, x2: W - R, y1: y(v), y2: y(v), stroke: "rgba(255,255,255,.08)" }));
      svg.appendChild(el("text", { x: L - 8, y: y(v) + 4, fill: "#64748b", "font-size": 11, "text-anchor": "end" }, (opts.tick || ((u) => u.toFixed(2)))(v)));
    }
    const gw = (W - L - R) / groups.length;
    const bands = groups.map((g, gi) => {
      const b = el("rect", { x: L + gi * gw + 4, y: T, width: gw - 8, height: H - T - B, rx: 8, fill: "rgba(255,255,255,0)" });
      svg.appendChild(b);
      svg.appendChild(el("text", { x: L + gi * gw + gw / 2, y: H - B + 18, fill: "#94a3b8", "font-size": 11, "text-anchor": "middle" }, g));
      return b;
    });
    const bars = groups.map(() => series.map((s) => { const r = el("rect", { rx: 3, fill: s.color }); svg.appendChild(r); return r; }));
    let geo = groups.map((_, gi) => series.map(() => ({ x: L + gi * gw + gw / 2, w: 0, v: lo })));
    const target = (grow) => groups.map((_, gi) => {
      const on = series.map((_, si) => si).filter((si) => vis[si]);
      const bw = Math.min(28, (gw - 22) / Math.max(1, on.length)), gap = 4;
      const x0 = L + gi * gw + (gw - bw * on.length - gap * (on.length - 1)) / 2;
      return series.map((_, si) => {
        const k = on.indexOf(si);
        return k < 0 ? { x: L + gi * gw + gw / 2, w: 0, v: lo } : { x: x0 + k * (bw + gap), w: bw, v: grow ? vals[si][gi] : lo };
      });
    });
    const paint = (g) => g.forEach((row, gi) => row.forEach((b, si) => {
      const r = bars[gi][si]; r.setAttribute("x", b.x); r.setAttribute("width", Math.max(0, b.w)); r.setAttribute("y", y(b.v)); r.setAttribute("height", Math.max(0, y(lo) - y(b.v)));
    }));
    let shown = false;
    function relayout(ms) {
      const from = geo, to = target(shown);
      tween(ms, (t) => { geo = from.map((row, gi) => row.map((a, si) => { const b = to[gi][si]; return { x: lerp(a.x, b.x, t), w: lerp(a.w, b.w, t), v: lerp(a.v, b.v, t) }; })); paint(geo); });
    }
    // start flat with the final x positions, grow when visible
    geo = target(false); paint(geo);
    // hover a group: highlight it, list the visible series' values
    let focusG = -1;
    const at = (gi) => {
      focusG = gi;
      bands.forEach((b, k) => b.setAttribute("fill", k === gi ? "rgba(255,255,255,.045)" : "rgba(255,255,255,0)"));
      bars.forEach((row, k) => row.forEach((r) => (r.style.opacity = k === gi ? "1" : ".45")));
      const rows = series.map((s, si) => ({ name: s.name, color: s.color, text: fmt(vals[si][gi]) })).filter((_, si) => vis[si]);
      const [px, py] = hostXY(svg, host, L + gi * gw + gw / 2, y(Math.max(...series.map((_, si) => (vis[si] ? vals[si][gi] : lo)))));
      showTip(host, f.tip, px, py, groups[gi], rows);
    };
    const leave = () => { focusG = -1; bands.forEach((b) => b.setAttribute("fill", "rgba(255,255,255,0)")); bars.flat().forEach((r) => (r.style.opacity = "1")); hideTip(f.tip); };
    const hit = el("rect", { x: L, y: T, width: W - L - R, height: H - T - B, fill: "transparent", tabindex: 0, style: "outline:none;cursor:pointer" });
    svg.appendChild(hit);
    const groupAt = (ev) => { const r = svg.getBoundingClientRect(), vx = ((ev.clientX - r.left) / r.width) * W; return Math.max(0, Math.min(groups.length - 1, Math.floor((vx - L) / gw))); };
    hit.addEventListener("pointermove", (ev) => at(groupAt(ev)));
    hit.addEventListener("pointerleave", leave);
    hit.addEventListener("focus", () => at(Math.max(0, focusG))); hit.addEventListener("blur", leave);
    hit.addEventListener("keydown", (ev) => { if (ev.key === "ArrowRight") at(Math.min(groups.length - 1, focusG + 1)); if (ev.key === "ArrowLeft") at(Math.max(0, focusG - 1)); });
    f.mount(svg);
    onVisible(host, () => { shown = true; relayout(800); });
    return {
      update(next) { vals = next.map((s) => s.values.slice()); if (shown) relayout(500); if (focusG >= 0) at(focusG); },
    };
  };
})();
