/* Static build only (scripts/build_static.py injects this file): answers the app's /api/* calls without a
 * Python server. Searches were precomputed by the real agents (data/search/*.json, written from the same
 * webapp.main.search route), play runs SarPlay (static-play.js), upload needs the models and stays local. */
(function () {
  const realFetch = window.fetch.bind(window);
  const json = (obj, status = 200) => new Response(JSON.stringify(obj), { status, headers: { "Content-Type": "application/json" } });
  const fail = (msg, status = 400) => json({ detail: msg }, status);
  const sessions = {};
  const getJSON = async (url) => { const r = await realFetch(url); if (!r.ok) throw new Error(`missing ${url}`); return r.json(); };
  const searchKey = (b) => `data/search/${b.photo}_${b.world}_${b.level}${b.world === "alt" ? "_" + Number(b.scan_cost) : ""}.json`;
  const NOTES = { gain: (g) => `Found ${g} person${g > 1 ? "s" : ""}!`, fa: "The detector fired, but nobody is there (false alarm).", none: "Nothing seen here." };

  async function route(path, body) {
    if (path === "/api/meta") return json(await getJSON("data/meta.json"));
    if (path === "/api/search") return json(await getJSON(searchKey(body)));
    if (path === "/api/samples") return json(await getJSON("data/samples.json"));
    const maps = path.match(/^\/api\/photo\/([\w-]+)\/maps$/);
    if (maps) return json(await getJSON(`data/maps/${maps[1]}.json`));
    if (path === "/api/analyze") return fail("Analysing your own photo needs the 12 model weights (about 1 GB) and runs in the local app: see the project README.", 503);
    if (path === "/api/play/start") {
      if (body.world !== "base") return fail("This online version plays the static world; the moving-people world runs in the local app.");
      const d = await getJSON(`data/play/${body.photo}.json`);
      const p = new SarPlay.Play(d, body.level), sid = Math.random().toString(36).slice(2);
      sessions[sid] = { p, body, done: false };
      return json({ sid, battery0: p.battery0, grid: d.grid, n_people: d.people.length, frame: p.frame(false), mask: p.mask() });
    }
    const compare = (s) => getJSON(searchKey({ photo: s.body.photo, world: "base", level: s.body.level })).then((r) => r.panels);
    if (path === "/api/play/step") {
      const s = sessions[body.sid];
      if (!s || s.done) return fail("no running play session", 404);
      const p = s.p, a = body.cell;
      if (p.visited[a]) return json({ ok: false, note: "Already visited: pick another cell." });
      if (!p.mask().includes(a)) return json({ ok: false, note: "Out of reach: not enough battery to fly there and back home." });
      const { fired, gain } = p.step(a);
      s.done = p.mask().length === 0;
      const out = { ok: true, note: gain ? NOTES.gain(gain) : fired ? NOTES.fa : NOTES.none, gain, fired, done: s.done,
                    frame: p.frame(s.done), mask: p.mask() };
      if (s.done) out.compare = await compare(s);
      return json(out);
    }
    if (path.startsWith("/api/play/land/")) {
      const s = sessions[path.split("/").pop()];
      if (!s || s.done) return fail("no running play session", 404);
      s.done = true;
      return json({ frame: s.p.frame(true), compare: await compare(s) });
    }
    return fail(`unknown route ${path}`, 404);
  }

  window.fetch = async (input, opts = {}) => {
    const url = typeof input === "string" ? input : input.url;
    const path = url.split("?")[0];
    if (!path.startsWith("/api/")) return realFetch(input, opts);
    try {
      const body = typeof opts.body === "string" ? JSON.parse(opts.body) : {};
      return await route(path, body);
    } catch (e) { return fail(e.message, 500); }
  };
})();
