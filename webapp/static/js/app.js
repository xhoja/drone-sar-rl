/* Mission Control app: test missions, your photo, you fly. Talks to the FastAPI backend (webapp/main.py)
 * or, in the static Hugging Face build, to static-api.js. Every mode runs in three steps: 1 choose the
 * photo and settings, 2 watch the flight (maps, camera, live scoreboard), 3 results (curve, test-set
 * context, model stats). One Player clock drives the 2D maps (MapView, one per strategy), the optional
 * 3D scene (MissionScene) and the numeric panels (Insights). */
(function () {
  const $ = (s) => document.querySelector(s);
  const $$ = (s) => Array.from(document.querySelectorAll(s));
  const api = async (url, opts) => {
    const r = await fetch(url, opts);
    if (!r.ok) { let m = r.statusText; try { m = (await r.json()).detail || m; } catch (e) {} throw new Error(m); }
    return r.json();
  };
  const post = (url, body) => api(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const seg = (id) => ({ get: () => $(`#${id} .on`).dataset.v, el: $(`#${id}`) });
  $$(".seg").forEach((s) => s.addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    s.querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
    s.dispatchEvent(new CustomEvent("change", { detail: b.dataset.v }));
  }));
  const photoUrl = (id) => `/api/photo/${id}/image`;
  const { nice, f3 } = Insights;
  const short = (id) => id.replace("test_", "");
  const chips = (list) => list.filter(Boolean).map((c) => `<span class="chip">${c}</span>`).join("");
  const people = (n) => `${n} ${n === 1 ? "person" : "people"}`;

  const WORLD = { base: "Static", a3: "People move", alt: "Altitude" };
  const WORLD_NOTE = {
    base: "People stay put. On the test photos the agent ties the greedy rule, and both find more than twice what the lawnmower finds.",
    a3: "People walk while the drone searches. The learned agent finds 1 to 3 points more than the greedy rule on the test photos. The gap is too small to be sure.",
    alt: "The drone can climb and scan a block of four cells at once. Scans add information but never beat the plain greedy rule.",
  };

  let meta = null, mode = "mission", step = 1, cur = null, play = null, scene = null, view = "maps", lastK = -1, sampleFile = null;
  const player = new Player();
  let views = [];
  const chart = new Insights.Chart($("#chart"));
  /* strategy colours, checked with the dataviz palette validator against the dark panel (#121a2e):
     lightness band, chroma, colour-blind and normal-vision separation all pass; green/pink sit in the
     colour-blind floor band, so names are always shown next to the colour (map headers, chart labels) */
  const PALETTE = { lawnmower: "#c4741c", "greedy-posterior": "#1baf7a", "scan-greedy": "#4c7fe0",
                    PPO: "#d6336c", "distilled+PPO": "#d6336c", "PPO-scan": "#d6336c", you: "#f8fafc" };

  function toast(msg, ms = 2400) {
    const t = $("#toast"); t.textContent = msg; t.classList.remove("hidden");
    clearTimeout(toast._h); toast._h = setTimeout(() => t.classList.add("hidden"), ms);
  }
  const loading = (on, txt = "") => { $("#loading").classList.toggle("hidden", !on); $("#loadingTxt").textContent = txt; };

  // ---- steps ------------------------------------------------------------------------------------
  /* step 2 and 3 need a mission of the current mode; while playing, results open once the search is over */
  const canResults = () => cur && cur.mode === mode && !(cur.play && !cur.done);
  function setStep(n) {
    if (n > 1 && !(cur && cur.mode === mode)) n = 1;
    if (n === 3 && !canResults()) n = 2;
    step = n;
    $$("main > section[data-step]").forEach((s) => s.classList.toggle("hidden", +s.dataset.step !== n));
    $$("#stepper button").forEach((b) => {
      const k = +b.dataset.step;
      b.classList.toggle("on", k === n);
      b.disabled = k === 2 ? !(cur && cur.mode === mode) : k === 3 ? !canResults() : false;
    });
    $("#cam")._key = null; lastK = -1;
    if (n === 3) { player.pause(); player.seek(player.steps); }
    if (n === 2 && scene && view === "3d") scene.resize && scene.resize();
    window.scrollTo({ top: 0, behavior: "smooth" });
  }
  $$("#stepper button").forEach((b) => (b.onclick = () => setStep(+b.dataset.step)));
  const refreshSteps = () => setStep(step);

  // ---- the current mission: one object every panel reads ------------------------------------------
  /* m = {id, img, grid, panels, cells, nPeople, battery0, world, level, upload, chips, ref, focus, mode} */
  function load(m) {
    m.panels.forEach((p) => { if (PALETTE[p.name]) p.color = PALETTE[p.name]; });
    m.mode = m.mode || mode;
    cur = m; lastK = -1;
    m.img = new Image(); m.img.src = m.url;
    m.img.onload = () => { $("#cam")._key = null; lastK = -1; if (m.upload) Insights.hits($("#context"), ctx()); };
    m.focus = m.focus ?? m.panels.length - 1;
    $("#title").innerHTML = chips(m.chips);
    $("#resChips").innerHTML = chips(m.chips);
    buildMaps();
    player.setSteps(Math.max(...m.panels.map((p) => p.frames.length)) - 1);
    $("#timeline").max = player.steps;
    // panels that do not change with time
    $("#ctxTitle").textContent = m.upload ? "Where the detector fired" : m.play && !m.done ? "Test set reference" : "Compared with all test photos";
    $("#pstatsTitle").textContent = m.upload ? "Model output on this photo" : "How the models did on this photo";
    $("#chartTitle").innerHTML = m.upload ? `Detector hits reached as the battery runs down <span class="sub">No ground truth on a new photo</span>`
                                          : `People found as the battery runs down`;
    $("#resTitle").textContent = m.upload ? "What the drone would check" : m.play ? "How your search went" : "How the three strategies did";
    $("#pLand").classList.toggle("hidden", !(m.play && !m.done));
    $("#toResults").classList.toggle("hidden", !!(m.play && !m.done));
    $("#toResults").classList.remove("pulse");
    $("#rNext").textContent = mode === "analyze" ? "Another photo" : "Next photo";
    chart.setData(ctx());
    if (m.upload) Insights.hits($("#context"), ctx());
    else Insights.context($("#context"), ctx());
    if (m.cells) Insights.photoStats($("#pstats"), ctx()); else $("#pstats").innerHTML = "";
    if (scene && view === "3d") load3d();
    refreshSteps();
  }

  const ctx = () => cur && Object.assign({}, cur, { metrics: meta.metrics, onFocus: setFocus, onHover: (a) => hoverAll(a),
    onSeek: (s) => { player.pause(); player.seek(s); }, onHighlight: (cells, color) => views.forEach((v) => (v.highlight = cells ? { cells, color } : null)) });

  function buildMaps() {
    const box = $("#maps"), n = cur.panels.length;
    box.className = `grid gap-3 ${n === 1 ? "single" : n === 4 ? "md:grid-cols-2 2xl:grid-cols-4" : "md:grid-cols-3"}`;
    box.innerHTML = cur.panels.map((p, i) => `<div class="mapcard" data-i="${i}" style="--c:${p.color}">
        <div class="maphead"><span class="flex items-center gap-2 font-semibold text-sm"><span class="sw" style="background:${p.color}"></span>${nice(p.name)}</span>
          <span class="font-mono text-sm" data-score></span></div>
        <div class="bar mx-2 mb-2"><i data-bat style="background:${p.color}"></i></div>
        <div class="mapbox"></div></div>`).join("");
    views = cur.panels.map((p, i) => {
      const card = box.children[i];
      const v = new MapView(card.querySelector(".mapbox"), { heat: $("#optHeat").checked, showPeople: $("#optPeople").checked, numbers: $("#optNums").checked, showFires: true });
      v.setImage(cur.img); v.setData({ grid: cur.grid, panel: p, cells: cur.cells, upload: !!cur.upload });
      v.onHover = (a, e) => { hoverAll(a); tip(a, e, i); };
      v.onClick = (a) => (cur.play && !cur.done ? onPlayClick(a) : setFocus(i));
      if (cur.play && !cur.done) v.mask = new Set(play.mask);
      card.querySelector(".maphead").onclick = () => setFocus(i);
      return v;
    });
    markFocus();
  }

  function setFocus(i) { if (!cur) return; cur.focus = i; if (chart.ctx) chart.ctx.focus = i; markFocus(); $("#cam")._key = null; lastK = -1; if (scene && view === "3d") scene.setFocus(i); }
  function markFocus() { $$("#maps .mapcard").forEach((c) => c.classList.toggle("focus", +c.dataset.i === cur.focus)); }
  function hoverAll(a) { views.forEach((v) => (v.hover = a)); }

  // tooltip with the numbers behind a cell
  function tip(a, e, i) {
    const t = $("#tip");
    if (a < 0 || !cur) { t.classList.add("hidden"); return; }
    const p = cur.panels[i], k = views[i].frameIndex(player.t), fr = p.frames[k];
    const look = fr.path.indexOf(a);
    let outcome = "Not searched yet";
    if (look >= 0) {
      const fired = fr.fired.includes(a), hit = fr.hit.includes(a);
      outcome = `Looked at step ${look + 1}. ${cur.upload ? (fired ? "Detector fires." : "Nothing detected.") : hit ? "Person found." : fired ? "False alarm." : "Nothing seen."}`;
    }
    const c = cur.cells;
    const rows = [[`Belief now (${nice(p.name)})`, f3(fr.belief[a])]];
    if (c) rows.unshift(["Overview prior", f3(c.prior[a])]);
    const hidden = cur.play && !cur.done && look < 0;  // playing: the detector is only known after a look
    if (c && cur.world !== "a3" && !hidden) rows.push(["Detector", `${f3(c.detector[a])}${c.fires.includes(a) ? " fires" : ""}`]);
    if (c && c.people_cells && $("#optPeople").checked && !cur.upload && !(cur.play && !cur.done) && cur.world !== "a3")
      rows.push(["People here", c.people_cells.includes(a) ? "yes" : "no"]);
    t.innerHTML = `<div class="font-semibold text-white mb-1">Cell ${MapView.cellName(a, cur.grid.cols)}</div>` +
      rows.map(([l, v]) => `<div class="flex justify-between gap-4"><span class="text-slate-400">${l}</span><span class="font-mono">${v}</span></div>`).join("") +
      `<div class="text-slate-400 mt-1">${outcome}</div>`;
    t.classList.remove("hidden");
    const x = Math.min(window.innerWidth - 250, e.clientX + 14), y = Math.min(window.innerHeight - 150, e.clientY + 14);
    t.style.left = `${x}px`; t.style.top = `${y}px`;
  }

  // ---- clock: draw every frame, recompute numbers when the step changes ----------------------------
  player.on((t) => {
    if (!cur) return;
    if (view === "maps") views.forEach((v) => v.draw(t));
    else if (scene) scene.setTime(t);
    const k = player.k;
    $("#timeline").value = t;
    $("#bPlay").textContent = player.playing ? "❚❚" : "▶";
    if (k === lastK) return;
    lastK = k;
    $("#stepChip").textContent = `step ${k} of ${player.steps}`;
    $("#toResults").classList.toggle("pulse", k >= player.steps && step === 2);
    const c = ctx();
    cur.panels.forEach((p, i) => {
      const s = Insights.stats(p, k, c), card = $(`#maps .mapcard[data-i="${i}"]`); if (!card) return;
      card.querySelector("[data-score]").innerHTML = cur.upload ? `<span class="text-amber-300">${s.det} hits</span>`
        : `<span class="text-emerald-300">${s.found}</span><span class="text-slate-500"> of ${cur.nPeople} found</span>`;
      card.querySelector("[data-bat]").style.width = `${(100 * (1 - s.used)).toFixed(0)}%`;
    });
    chart.ctx.focus = cur.focus; chart.update(k);
    $("#summary").innerHTML = Insights.summary(c, k);
    Insights.scoreboard($("#score"), c, k);
    if (step === 2) Insights.camera($("#cam"), $("#camStrip"), $("#camCap"), c, k);
  });

  // ---- transport ---------------------------------------------------------------------------------
  $("#timeline").addEventListener("input", (e) => { player.pause(); player.seek(parseFloat(e.target.value)); });
  $("#bPlay").onclick = () => (player.playing ? player.pause() : player.play());
  $("#bBack").onclick = () => { player.pause(); player.seek(Math.ceil(player.t) - 1); };
  $("#bFwd").onclick = () => { player.pause(); player.seek(Math.floor(player.t) + 1); };
  $("#speed").addEventListener("change", (e) => (player.speed = parseFloat(e.detail)));
  document.addEventListener("keydown", (e) => {
    if (step !== 2) return;
    if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement.tagName) && document.activeElement.type !== "range") return;
    if (e.code === "Space") { e.preventDefault(); $("#bPlay").click(); }
    if (e.code === "ArrowLeft") $("#bBack").click();
    if (e.code === "ArrowRight") $("#bFwd").click();
  });
  const opt = (id, key) => ($(id).onchange = (e) => { views.forEach((v) => (v.opts[key] = e.target.checked)); if (scene && key === "showPeople") { scene.opts.showAnswer = e.target.checked; scene.setTime(player.t); scene._applyStep(player.k, true); } });
  opt("#optHeat", "heat"); opt("#optPeople", "showPeople"); opt("#optNums", "numbers");
  $("#toResults").onclick = () => setStep(3);

  // ---- results actions ----------------------------------------------------------------------------
  $("#rReplay").onclick = () => { setStep(2); player.seek(0); player.play(); };
  $("#rChange").onclick = () => setStep(1);
  $("#rNext").onclick = () => {
    if (mode === "mission") { randomPhoto($("#mPhoto")); $("#mGo").click(); }
    else if (mode === "play") { randomPhoto($("#pPhoto")); $("#pGo").click(); }
    else setStep(1);
  };

  // ---- 3D view (loaded on demand) ---------------------------------------------------------------
  $("#viewMode").addEventListener("change", (e) => {
    view = e.detail;
    $("#maps").classList.toggle("hidden", view !== "maps");
    $("#view3d").classList.toggle("hidden", view !== "3d");
    if (view === "3d") {
      if (!scene) {
        try { scene = new MissionScene($("#view3d")); scene.external = true; }
        catch (err) { $("#nogl").classList.remove("hidden"); console.error(err); return; }
        scene.onCellClick = (a) => (cur && cur.play && !cur.done ? onPlayClick(a) : null);
      }
      if (cur) load3d();
    }
  });
  function load3d() {
    scene.opts.showAnswer = $("#optPeople").checked && !(cur.play && !cur.done) && !cur.upload;
    scene.setPhoto(cur.url, cur.grid.rows, cur.grid.cols);
    scene.extraTiles = cur.upload ? { detect: new Set(cur.cells.fires) } : {};
    scene.focus = cur.focus; scene.setPanels(cur.panels, cur.grid); scene.setTime(player.t);
  }

  // ---- photos and the step 1 preview ------------------------------------------------------------
  function fillPhotos(sel) {
    sel.innerHTML = meta.photos.map((p) => `<option value="${p.id}">${short(p.id)}, ${people(p.people)}${p.clean ? ", clean" : ""}</option>`).join("");
    sel.value = "test_MOB_0002";
  }
  const randomPhoto = (sel) => { sel.value = meta.photos[Math.floor(Math.random() * meta.photos.length)].id; preview(); };
  const photoInfo = (id) => meta.photos.find((p) => p.id === id);

  function showPreview(src, list) {
    const img = $("#prevImg");
    $("#prevEmpty").classList.toggle("hidden", !!src);
    img.classList.toggle("hidden", !src);
    if (src && img.getAttribute("src") !== src) img.src = src;
    $("#prevChips").innerHTML = chips(list || []);
  }
  function preview() {
    if (!meta) return;
    if (mode === "analyze") {
      if (sampleFile) showPreview(sampleFile.thumb, [short(sampleFile.id), "Sample from the test set", `${sampleFile.width} × ${sampleFile.height}`]);
      else if (file) showPreview(file._url, [file.name, `${(file.size / 1e6).toFixed(1)} MB`, "Your photo"]);
      else showPreview(null, []);
      return;
    }
    const id = (mode === "play" ? $("#pPhoto") : $("#mPhoto")).value, p = photoInfo(id);
    if (!p) return showPreview(null, []);
    showPreview(photoUrl(id), [short(id), mode === "play" ? `${people(p.people)} hidden` : people(p.people),
                              p.clean ? "Clean test photo" : "Similar photos in training"]);
  }
  $("#mPhoto").onchange = preview; $("#pPhoto").onchange = preview;

  function reference(world, level, scan) {
    const cv = meta.curves && meta.curves.worlds; if (!cv) return null;
    const key = world === "alt" ? `alt_${Number(scan)}` : world, li = meta.levels.indexOf(level), M = meta.metrics || {};
    const curves = cv[key] && cv[key][String(level)]; if (!curves) return null;
    const oracle = world === "base" ? M.search?.test_full?.oracle?.[li] : world === "a3" ? M.a3_test_full?.oracle?.[li] : null;
    return { curves, grid: meta.curves.grid, n: meta.curves.n_photos, oracle,
             label: `${WORLD[world].toLowerCase()} world, battery ${level}${world === "alt" ? `, scan cost ${scan}` : ""}` };
  }

  // ---- mode switching ---------------------------------------------------------------------------
  function setMode(m) {
    mode = m;
    $$("#modeTabs .tab").forEach((t) => t.classList.toggle("tab-on", t.dataset.mode === m));
    $$("[data-pane]").forEach((p) => p.classList.toggle("hidden", p.dataset.pane !== m));
    history.replaceState(null, "", `#${m}`);
    player.pause();
    preview();
    setStep(1);
  }
  $$("#modeTabs .tab").forEach((t) => (t.onclick = () => setMode(t.dataset.mode)));

  // ---- test missions ----------------------------------------------------------------------------
  $("#mWorld").addEventListener("change", (e) => { $("#mScanWrap").classList.toggle("hidden", e.detail !== "alt"); $("#mWorldNote").textContent = WORLD_NOTE[e.detail]; });
  $("#mRandom").onclick = () => randomPhoto($("#mPhoto"));
  $("#mGo").onclick = async () => {
    const body = { photo: $("#mPhoto").value, world: seg("mWorld").get(), level: +seg("mLevel").get(), scan_cost: +seg("mScan").get() };
    loading(true, "Flying the three strategies");
    try {
      const r = await post("/api/search", body);
      load({ id: `${r.photo}|${r.world}|${r.level}|${r.scan_cost}`, url: photoUrl(r.photo), grid: r.grid, panels: r.panels, cells: r.cells,
             nPeople: r.n_people, battery0: r.battery0, world: r.world, level: r.level,
             chips: [short(r.photo), WORLD[r.world], `Battery ${r.level}`, r.world === "alt" ? `Scan cost ${r.scan_cost}` : null, people(r.n_people)],
             ref: reference(r.world, r.level, r.scan_cost) });
      setStep(2); player.seek(0); player.play();
    } catch (e) { toast(e.message, 4000); } finally { loading(false); }
  };

  // ---- your photo -------------------------------------------------------------------------------
  const drop = $("#drop"); let file = null;
  const pick = (f) => {
    if (!f) return;
    if (file && file._url) URL.revokeObjectURL(file._url);
    file = f; file._url = URL.createObjectURL(f); sampleFile = null;
    $("#dropTxt").textContent = f.name; $$("#samples .sample").forEach((s) => s.classList.remove("on"));
    $("#aGo").disabled = !meta.upload; preview();
  };
  $("#aFile").onchange = (e) => pick(e.target.files[0]);
  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => pick(e.dataTransfer.files[0]));

  function showAnalysis(r, label) {
    load({ id: r.photo, url: r.url || photoUrl(r.photo), grid: r.grid, panels: r.panels, upload: true, nPeople: 0, battery0: r.battery0,
           world: "base", level: r.level, cells: { prior: r.prior, detector: r.detector, fires: r.fires }, seconds: r.seconds, full: r.full,
           chips: [label, `${r.fires.length} detector hits`, `Battery ${r.level}`, r.detector_name === "sard" ? "SARD adapted detector" : null], ref: null });
    const secs = (r.seconds.overview + r.seconds.detector).toFixed(1);
    $("#aInfo").textContent = r.precomputed ? `Analysed in advance with ${r.n_models.overview} overview and ${r.n_models.detector} detector models.`
      : `${r.n_models.overview} overview and ${r.n_models.detector} detector models in ${secs} seconds${r.tta ? " with flip averaging" : ""}.`;
    setStep(2); player.seek(0); setTimeout(() => player.play(), 600);
  }

  $("#aGo").onclick = async () => {
    const level = seg("aLevel").get(), full = $("#aFull").checked;
    const det = meta.sard_detector ? seg("aDet").get() : "heridal";
    if (sampleFile && meta.static) {  // static build: analyses of the samples were precomputed
      try { const r = await api(`data/samples/${sampleFile.id}_${level}.json`); showAnalysis({ ...r, precomputed: true }, short(sampleFile.id)); }
      catch (e) { toast(e.message, 4000); }
      return;
    }
    if (sampleFile && det === "heridal") {  // local server: serve the cached analysis of a sample when there is one (instant)
      try { const r = await api(`/api/samples/${sampleFile.id}/analysis?level=${level}&full=${full}`); showAnalysis(r, short(sampleFile.id)); return; }
      catch (e) { /* not cached: analyse live below */ }
    }
    let f = file, label = file ? file.name : "";
    if (sampleFile) { f = await (await fetch(sampleFile.url)).blob(); label = short(sampleFile.id); }
    if (!f) return;
    const fd = new FormData(); fd.append("file", f, label || "photo.jpg");
    const gpu = meta.device && meta.device !== "cpu";
    loading(true, full ? `Full ensemble, about ${gpu ? "2" : "30"} seconds` : `Quick mode, about ${gpu ? "1" : "5"} second${gpu ? "" : "s"}`);
    try { showAnalysis(await api(`/api/analyze?level=${level}&full=${full}&detector=${det}`, { method: "POST", body: fd }), label); }
    catch (e) { toast(e.message, 5000); } finally { loading(false); }
  };

  async function initSamples() {
    let list = [];
    try { list = await api("/api/samples"); } catch (e) {}
    if (!list.length) { $("#samples").innerHTML = ""; $("#samplesNote").textContent = "No sample photos installed. See webapp/README.md."; return; }
    $("#samples").innerHTML = list.map((s, i) => `<button class="sample" data-i="${i}" title="${short(s.id)}, ${people(s.people)}">
      <img src="${s.thumb}" alt="${s.id}" loading="lazy"><span>${short(s.id)}</span></button>`).join("");
    $$("#samples .sample").forEach((b) => (b.onclick = () => {
      sampleFile = list[+b.dataset.i]; file = null;
      $$("#samples .sample").forEach((x) => x.classList.toggle("on", x === b));
      $("#dropTxt").textContent = "Or drop your own photo here";
      $("#aGo").disabled = !(meta.upload || meta.static);
      preview();
    }));
    $("#samplesNote").innerHTML = meta.static ? "Full size test photos. Click one, then Analyse."
      : `Full size test photos. Click one, then Analyse. You can also <a class="underline" href="${list[0].url}" download>download one</a> and drop it in.`;
  }

  // ---- you fly ----------------------------------------------------------------------------------
  $("#pRandom").onclick = () => randomPhoto($("#pPhoto"));
  $("#pGo").onclick = async () => {
    loading(true);
    try {
      const body = { photo: $("#pPhoto").value, world: seg("pWorld").get(), level: +seg("pLevel").get() };
      const r = await post("/api/play/start", body);
      play = { ...r, body, mask: r.mask, busy: false };
      const panel = { name: "you", color: "#f8fafc", frames: [r.frame] };
      let cells = null;
      try { cells = await api(`/api/photo/${body.photo}/maps`); } catch (e) {}
      $("#compare").classList.add("hidden");
      load({ id: `play|${r.sid}`, url: photoUrl(body.photo), grid: r.grid, panels: [panel], cells: cells && { ...cells, people_cells: [] }, play: true, done: false,
             nPeople: r.n_people, battery0: r.battery0, world: body.world, level: body.level, focus: 0,
             chips: ["Your search", short(body.photo), WORLD[body.world], `Battery ${body.level}`, `${people(r.n_people)} hidden`],
             ref: reference(body.world, body.level) });
      play.cellsFull = cells;
      setStep(2);
      toast("Click a cell on the map to fly there", 3000);
    } catch (e) { toast(e.message, 4000); } finally { loading(false); }
  };
  async function onPlayClick(cell) {
    if (!play || cur.done || play.busy) return;
    play.busy = true;
    try {
      const r = await post("/api/play/step", { sid: play.sid, cell });
      if (!r.ok) { toast(r.note); return; }
      const panel = cur.panels[0];
      panel.frames.push(r.frame); play.mask = r.mask;
      views[0].mask = new Set(r.mask);
      player.setSteps(panel.frames.length - 1, player.t); $("#timeline").max = player.steps; lastK = -1;
      player.play();
      toast(r.note, 1800);
      if (r.done) finishPlay(r);
    } catch (e) { toast(e.message, 4000); } finally { play.busy = false; }
  }
  $("#pLand").onclick = async () => {
    if (!play || cur.done) return;
    finishPlay(await post(`/api/play/land/${play.sid}`, {}));
  };
  function finishPlay(r) {
    const you = cur.panels[0], n = play.n_people;
    you.frames[you.frames.length - 1] = r.frame;
    const all = [you, ...r.compare];
    const score = (p) => p.frames[p.frames.length - 1].n_found;
    $("#compare").classList.remove("hidden");
    $("#compare").innerHTML = `<div class="panel p-4"><div class="h3 mb-3">Same photo, same battery</div><div class="grid sm:grid-cols-2 lg:grid-cols-4 gap-3">` +
      all.map((p) => `<div class="tile px-3 py-2 flex items-center justify-between"><span class="flex items-center gap-2 text-sm"><span class="sw" style="background:${p.color}"></span>${nice(p.name)}</span><span class="font-mono text-lg text-white">${score(p)} of ${n}</span></div>`).join("") +
      `</div><p class="hint mt-3">Watch again replays all four side by side.</p></div>`;
    cur.done = true; views[0].mask = null;
    toast(`Search over. You found ${score(you)} of ${n}.`, 3500);
    setTimeout(() => {
      load({ ...cur, id: `${cur.id}|all`, panels: all, done: true, cells: play.cellsFull, focus: 0,
             chips: [short(play.body.photo), WORLD[play.body.world], `Battery ${play.body.level}`, people(n)] });
      setStep(3);
    }, 1200);
  }

  // ---- boot -------------------------------------------------------------------------------------
  (async () => {
    meta = await api("/api/meta");
    fillPhotos($("#mPhoto")); fillPhotos($("#pPhoto"));
    $("#mWorldNote").textContent = WORLD_NOTE.base;
    if (meta.static) {
      $("#aInfo").textContent = "In this online version the sample photos were analysed in advance. Your own photo needs the model weights and runs in the local app.";
      $("#drop").classList.add("hidden"); $("#aFull").closest("label").classList.add("hidden");
      const a3 = $('#pWorld button[data-v="a3"]'); if (a3) a3.remove();
    } else if (!meta.upload) $("#aInfo").textContent = "Photo analysis is not available here because the model weights are not installed.";
    if (meta.upload && meta.sard_detector) $("#aDetWrap").classList.remove("hidden");
    if (meta.upload && !meta.static && meta.device && meta.device !== "cpu") {
      // On a GPU the full test-set ensemble takes about 2 s, so it becomes the default.
      $("#aFull").checked = true;
      $("#aFullHint").textContent = `15 overview and 5 detector models with flip averaging, as on the test set. About 2 seconds on this ${meta.device === "mps" ? "Mac's GPU" : "GPU"}. Off uses 5 and 5 models.`;
    }
    initSamples();
    const m = (location.hash || "#mission").slice(1);
    setMode(["mission", "analyze", "play"].includes(m) ? m : "mission");
  })().catch((e) => toast(e.message, 5000));
})();
