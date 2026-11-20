/* Play mode without a server: a JavaScript port of sar.env.SearchEnv for the static world (no moving people,
 * no scans), used by the static Hugging Face build. Same battery rule (visit = 1 + flight distance, must still
 * reach home), same detector outcomes and the same BeliefModel.update as the Python environment; checked
 * step by step against it by tests/test_static_play.py. Works in the browser (window.SarPlay) and in node. */
(function (root) {
  const EPS = 1e-6, HOME = [-0.5, -0.5];
  const odds = (p) => { p = Math.min(Math.max(p, EPS), 1 - EPS); return p / (1 - p); };
  const prob = (o) => o / (1 + o);
  const r2 = (x) => Math.round(x * 100) / 100, r4 = (x) => Math.round(x * 1e4) / 1e4;

  function neighbours(R, C) {
    const nb = [];
    for (let r = 0; r < R; r++) for (let c = 0; c < C; c++) {
      const l = [];
      for (let dr = -1; dr <= 1; dr++) for (let dc = -1; dc <= 1; dc++)
        if ((dr || dc) && r + dr >= 0 && r + dr < R && c + dc >= 0 && c + dc < C) l.push((r + dr) * C + c + dc);
      nb.push(l);
    }
    return nb;
  }

  class Play {
    /* d: data/play/<photo>.json; level: battery level (16 / 24 / 32) */
    constructor(d, level) {
      this.d = d; const R = d.grid.rows, C = d.grid.cols; this.n = R * C;
      this.centres = d.grid.centres; this.nb = neighbours(R, C);
      this.homeDist = this.centres.map(([r, c]) => Math.hypot(r - HOME[0], c - HOME[1]));
      this.battery0 = d.battery[String(level)];
      this.has = new Array(this.n).fill(false); d.people.forEach((cells) => cells.forEach((a) => (this.has[a] = true)));
      this.visited = new Array(this.n).fill(false); this.outcome = new Array(this.n).fill(0); this.hit = new Array(this.n).fill(false);
      this.belief = d.prior.slice(); this.pos = HOME.slice(); this.battery = this.battery0;
      this.found = new Array(d.people.length).fill(false); this.path = []; this.steps = 0;
    }
    dist(a) { const [r, c] = this.centres[a]; return Math.hypot(r - this.pos[0], c - this.pos[1]); }
    mask() {
      const m = [];
      for (let a = 0; a < this.n; a++) if (!this.visited[a] && 1 + this.dist(a) + this.homeDist[a] <= this.battery + 1e-9) m.push(a);
      return m;
    }
    step(a) {
      const cost = 1 + this.dist(a);
      this.battery -= cost; this.visited[a] = true; this.path.push(a); this.steps++;
      this.pos = this.centres[a].slice();
      const fired = this.d.fires.includes(a);
      this.outcome[a] = fired ? 1 : -1;
      const m = this.d.belief_model, b = this.belief;  // BeliefModel.update
      const bc = prob(odds(b[a]) * odds(this.d.q[a]) / odds(m.base_rate));
      b[a] = bc;
      for (const j of this.nb[a]) if (!this.visited[j]) b[j] = prob(odds(b[j]) * (bc * m.lift_pos + (1 - bc) * m.lift_neg));
      let gain = 0;
      if (fired) this.d.people.forEach((cells, p) => { if (!this.found[p] && cells.includes(a)) { this.found[p] = true; gain++; } });
      this.hit[a] = this.has[a] && fired;
      return { fired, gain };
    }
    frame(showPeople) {
      const idx = (arr) => arr.reduce((o, v, i) => (v ? (o.push(i), o) : o), []);
      return { step: this.steps, pos: this.pos.slice(), path: this.path.slice(), visited: idx(this.visited),
               fired: idx(this.visited.map((v, i) => v && this.outcome[i] > 0)), hit: idx(this.hit),
               belief: this.belief.map(r4), people: showPeople ? this.d.people.map((c) => c.slice()) : [],
               found: showPeople ? this.found.slice() : [], n_found: this.found.filter(Boolean).length,
               battery: r2(this.battery), scanned: [], scan_q: [] };
    }
  }

  const api = { Play, neighbours };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.SarPlay = api;
})(typeof window !== "undefined" ? window : globalThis);
