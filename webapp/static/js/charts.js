/* Tiny SVG charts (no library): line chart of share found vs battery, grouped bars for CV vs test. */
(function () {
  const NS = "http://www.w3.org/2000/svg";
  const el = (tag, attrs, text) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (text != null) e.textContent = text; return e; };

  window.drawLines = function (host, xs, series, opts = {}) {
    const W = 560, H = 340, L = 46, R = 150, T = 34, B = 44;
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, width: "100%", role: "img", "aria-label": opts.title || "chart" });
    const x = (i) => L + (i / (xs.length - 1)) * (W - L - R);
    const y = (v) => T + (1 - v) * (H - T - B);
    svg.appendChild(el("text", { x: L, y: 18, fill: "#cbd5e1", "font-size": 13, "font-weight": 600 }, opts.title || ""));
    for (let v = 0; v <= 1.0001; v += 0.25) {
      svg.appendChild(el("line", { x1: L, x2: W - R, y1: y(v), y2: y(v), stroke: "rgba(255,255,255,.08)" }));
      svg.appendChild(el("text", { x: L - 8, y: y(v) + 4, fill: "#64748b", "font-size": 11, "text-anchor": "end" }, Math.round(v * 100) + "%"));
    }
    xs.forEach((v, i) => svg.appendChild(el("text", { x: x(i), y: H - B + 18, fill: "#94a3b8", "font-size": 11, "text-anchor": "middle" }, v)));
    if (opts.xlabel) svg.appendChild(el("text", { x: (L + W - R) / 2, y: H - 6, fill: "#64748b", "font-size": 11, "text-anchor": "middle" }, opts.xlabel));
    const labels = [];
    series.forEach((s) => {
      const d = s.ys.map((v, i) => `${i ? "L" : "M"}${x(i)},${y(v)}`).join(" ");
      svg.appendChild(el("path", { d, fill: "none", stroke: s.color, "stroke-width": 2.5, "stroke-dasharray": s.dash ? "5 4" : "none", "stroke-linecap": "round" }));
      s.ys.forEach((v, i) => {
        const c = el("circle", { cx: x(i), cy: y(v), r: 4, fill: s.color });
        c.appendChild(el("title", {}, `${s.name}, battery ${xs[i]}: ${(100 * v).toFixed(1)}%`));
        svg.appendChild(c);
      });
      labels.push({ y: y(s.ys[s.ys.length - 1]), s });
    });
    labels.sort((a, b) => a.y - b.y);  // end labels, nudged apart so they never overlap
    for (let i = 1; i < labels.length; i++) labels[i].y = Math.max(labels[i].y, labels[i - 1].y + 14);
    labels.forEach(({ y: yy, s }) => svg.appendChild(el("text", { x: W - R + 8, y: yy + 4, fill: s.color, "font-size": 11.5, "font-weight": 600 }, s.name)));
    host.innerHTML = ""; host.appendChild(svg);
  };

  window.drawBars = function (host, groups, series, opts = {}) {
    // groups: labels on x; series: [{name, color, values[]}] values in [lo, hi]
    const W = 560, H = 300, L = 46, R = 12, T = 40, B = 46;
    const lo = opts.min ?? 0, hi = opts.max ?? 1;
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, width: "100%", role: "img", "aria-label": opts.title || "chart" });
    const y = (v) => T + (1 - (v - lo) / (hi - lo)) * (H - T - B);
    svg.appendChild(el("text", { x: L, y: 18, fill: "#cbd5e1", "font-size": 13, "font-weight": 600 }, opts.title || ""));
    for (let k = 0; k <= 4; k++) {
      const v = lo + (k / 4) * (hi - lo);
      svg.appendChild(el("line", { x1: L, x2: W - R, y1: y(v), y2: y(v), stroke: "rgba(255,255,255,.08)" }));
      svg.appendChild(el("text", { x: L - 8, y: y(v) + 4, fill: "#64748b", "font-size": 11, "text-anchor": "end" }, v.toFixed(2)));
    }
    const gw = (W - L - R) / groups.length, bw = Math.min(26, (gw - 18) / series.length);
    groups.forEach((g, gi) => {
      const x0 = L + gi * gw + (gw - bw * series.length - 4 * (series.length - 1)) / 2;
      series.forEach((s, si) => {
        const v = s.values[gi], x = x0 + si * (bw + 4);
        const r = el("rect", { x, y: y(v), width: bw, height: y(lo) - y(v), rx: 3, fill: s.color });
        r.appendChild(el("title", {}, `${g} · ${s.name}: ${v.toFixed(3)}`));
        svg.appendChild(r);
      });
      svg.appendChild(el("text", { x: L + gi * gw + gw / 2, y: H - B + 18, fill: "#94a3b8", "font-size": 11, "text-anchor": "middle" }, g));
    });
    let lx = L;
    series.forEach((s) => { svg.appendChild(el("rect", { x: lx, y: 26, width: 10, height: 10, rx: 2, fill: s.color })); svg.appendChild(el("text", { x: lx + 14, y: 35, fill: "#cbd5e1", "font-size": 11 }, s.name)); lx += 16 + s.name.length * 6.4; });
    host.innerHTML = ""; host.appendChild(svg);
  };
})();
