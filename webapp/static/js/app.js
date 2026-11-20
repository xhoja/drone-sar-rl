/* Mission Control app: test missions, your photo, play. Talks to the FastAPI backend (webapp/main.py). */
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

  const WORLD_NOTE = {
    base: "Static world: people stay put. Measured on the test photos, PPO ties greedy and both find far more than the lawnmower.",
    a3: "People move (random walk). The learned agent (distilled + PPO) revisits less and follows the belief; on average +0.01 to +0.03 over greedy.",
    alt: "Altitude action: the drone can climb and scan a 2×2 block (cyan). Scans carry information but never paid for their battery in our results.",
  };
  const NICE = { lawnmower: "Lawnmower", "greedy-posterior": "Greedy (belief)", "scan-greedy": "Scan-greedy", PPO: "PPO agent",
                 "distilled+PPO": "Distilled + PPO", "PPO-scan": "PPO-scan", you: "You" };

  let meta = null, scene = null, mode = "mission", current = null, play = null, upload = null;
  try { scene = new MissionScene($("#view")); } catch (e) { $("#nogl").classList.remove("hidden"); console.error(e); }

  function toast(msg, ms = 2200) {
    const t = $("#toast"); t.textContent = msg; t.classList.remove("hidden");
    clearTimeout(toast._h); toast._h = setTimeout(() => t.classList.add("hidden"), ms);
  }
  const loading = (on) => $("#loading").classList.toggle("hidden", !on);

  // ---- timeline + camera ------------------------------------------------------------------------
  const tl = $("#timeline");
  function syncTimeline() { if (!scene) return; tl.max = scene.steps; tl.value = scene.t; $("#bPlay").textContent = scene.playing ? "❚❚" : "▶"; requestAnimationFrame(syncTimeline); }
  syncTimeline();
  tl.addEventListener("input", () => { scene.pause(); scene.seek(parseFloat(tl.value)); });
  $("#bPlay").onclick = () => (scene.playing ? scene.pause() : scene.play());
  $("#bBack").onclick = () => { scene.pause(); scene.seek(Math.ceil(scene.t) - 1); };
  $("#bFwd").onclick = () => { scene.pause(); scene.seek(Math.floor(scene.t) + 1); };
  $("#speed").addEventListener("change", (e) => (scene.speed = parseFloat(e.detail)));
  $("#cam").addEventListener("change", (e) => scene.view(e.detail));
  $("#answer").onchange = (e) => { scene.opts.showAnswer = e.target.checked; scene.seek(scene.t); };
  $("#solo").onchange = (e) => (scene.hideOthers = e.target.checked);

  // ---- strategy cards ---------------------------------------------------------------------------
  function renderCards(frames, panels, nPeople, battery0, extra = {}) {
    $("#cards").innerHTML = panels.map((p, i) => {
      const f = frames[i];
      const fa = f.fired.filter((a) => !f.hit.includes(a)).length;
      const found = extra.detections ? `${(p.detections || []).filter((a) => f.path.includes(a)).length} detections`
                                     : `${f.n_found} / ${nPeople} found`;
      return `<div class="card ${i === scene.focus ? "focus" : ""}" style="--c:${p.color}" data-i="${i}">
        <div class="flex items-center justify-between"><span class="flex items-center gap-2 font-semibold text-sm">
          <span class="sw" style="background:${p.color}"></span>${NICE[p.name] || p.name}</span>
          <span class="font-mono text-sm ${extra.detections ? "text-amber-300" : "text-emerald-300"}">${found}</span></div>
        <div class="bar mt-2"><i style="width:${(100 * f.battery / battery0).toFixed(0)}%;background:${p.color}"></i></div>
        <div class="flex justify-between text-[11px] text-slate-400 mt-1"><span>battery ${f.battery.toFixed(1)} / ${battery0.toFixed(0)}</span>
          <span>${f.path.length} moves${extra.detections ? "" : ` · ${fa} false alarm${fa === 1 ? "" : "s"}`}${f.scanned.length ? ` · ${f.scanned.length} scans` : ""}</span></div>
      </div>`;
    }).join("");
    $$("#cards .card").forEach((c) => (c.onclick = () => { scene.setFocus(+c.dataset.i); }));
  }

  function bindScene(panels, nPeople, battery0, title, extra = {}) {
    scene.onStep = (k, frames) => {
      $("#hudStep").textContent = `step ${k} / ${scene.steps}`;
      renderCards(frames, panels, nPeople, battery0, extra);
    };
    $("#hudTitle").textContent = title;
  }

  // ---- photos -----------------------------------------------------------------------------------
  function fillPhotos(sel) {
    sel.innerHTML = meta.photos.map((p) => `<option value="${p.id}">${p.id.replace("test_", "")} · ${p.people} people${p.clean ? " · clean" : ""}</option>`).join("");
    sel.value = "test_MOB_0002";
  }
  const randomPhoto = (sel) => { sel.value = meta.photos[Math.floor(Math.random() * meta.photos.length)].id; };

  // ---- mode switching ---------------------------------------------------------------------------
  function setMode(m) {
    mode = m;
    $$("#modeTabs .tab").forEach((t) => t.classList.toggle("tab-on", t.dataset.mode === m));
    $$("[data-pane]").forEach((p) => p.classList.toggle("hidden", p.dataset.pane !== m));
    $("#compare").classList.add("hidden");
    if (scene) { scene.onCellClick = m === "play" ? onPlayClick : null; scene.extraTiles = {}; }
    history.replaceState(null, "", `#${m}`);
  }
  $$("#modeTabs .tab").forEach((t) => (t.onclick = () => setMode(t.dataset.mode)));

  // ---- mission ----------------------------------------------------------------------------------
  $("#mWorld").addEventListener("change", (e) => { $("#mScanWrap").classList.toggle("hidden", e.detail !== "alt"); $("#mWorldNote").textContent = WORLD_NOTE[e.detail]; });
  $("#mRandom").onclick = () => randomPhoto($("#mPhoto"));
  $("#mGo").onclick = async () => {
    const body = { photo: $("#mPhoto").value, world: seg("mWorld").get(), level: +seg("mLevel").get(), scan_cost: +seg("mScan").get() };
    loading(true);
    try {
      const r = await post("/api/search", body);
      current = r;
      scene.opts.showAnswer = $("#answer").checked;
      scene.setPhoto(`/api/photo/${r.photo}/image`, r.grid.rows, r.grid.cols);
      scene.focus = r.panels.length - 1;
      bindScene(r.panels, r.n_people, r.battery0,
        `${r.photo} · ${meta.worlds[r.world]} · battery ${r.level}${r.scan_cost ? ` · scan cost ${r.scan_cost}` : ""} · ${r.n_people} people`);
      scene.setPanels(r.panels, r.grid);
      scene.play();
    } catch (e) { toast(e.message, 4000); } finally { loading(false); }
  };

  // ---- your photo -------------------------------------------------------------------------------
  const drop = $("#drop"); let file = null;
  const pick = (f) => { if (!f) return; file = f; $("#dropTxt").textContent = `${f.name} · ${(f.size / 1e6).toFixed(1)} MB`; $("#aGo").disabled = !meta.upload; };
  $("#aFile").onchange = (e) => pick(e.target.files[0]);
  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => pick(e.dataTransfer.files[0]));
  $("#aDet").onchange = () => { scene.extraTiles = $("#aDet").checked && upload ? { detect: new Set(upload.fires) } : {}; scene.seek(scene.t); };
  $("#aGo").onclick = async () => {
    if (!file) return;
    const fd = new FormData(); fd.append("file", file);
    loading(true);
    try {
      const r = await api(`/api/analyze?level=${seg("aLevel").get()}&full=${$("#aFull").checked}`, { method: "POST", body: fd });
      upload = r;
      scene.opts.showAnswer = false;
      scene.setPhoto(`/api/photo/${r.photo}/image`, r.grid.rows, r.grid.cols);
      scene.extraTiles = $("#aDet").checked ? { detect: new Set(r.fires) } : {};
      scene.focus = r.panels.length - 1;
      bindScene(r.panels, 0, r.battery0, `Your photo · ${r.fires.length} detector hits of 48 cells · battery ${r.level}`, { detections: true });
      scene.setPanels(r.panels, r.grid);
      $("#aLayers").classList.remove("hidden");
      $("#aInfo").innerHTML = `${r.full ? "Full ensemble" : "Quick mode"}: overview ${r.n_models.overview} model${r.n_models.overview > 1 ? "s" : ""} in ${r.seconds.overview}s · detector ${r.n_models.detector} model${r.n_models.detector > 1 ? "s" : ""} × 48 cells in ${r.seconds.detector}s${r.tta ? " · flip averaging" : ""}.<br>` +
        `Columns start as the overview prior; orange tiles are cells where the detector fires. The agents fly to the tallest columns first.`;
      setTimeout(() => scene.play(), 900);
    } catch (e) { toast(e.message, 5000); } finally { loading(false); }
  };

  // ---- play -------------------------------------------------------------------------------------
  $("#pRandom").onclick = () => randomPhoto($("#pPhoto"));
  $("#pGo").onclick = async () => {
    loading(true);
    try {
      const body = { photo: $("#pPhoto").value, world: seg("pWorld").get(), level: +seg("pLevel").get() };
      const r = await post("/api/play/start", body);
      play = { ...r, body, frames: [r.frame], panel: { name: "you", color: "#f8fafc", frames: [r.frame] }, busy: false };
      scene.opts.showAnswer = false; scene.focus = 0;
      scene.setPhoto(`/api/photo/${body.photo}/image`, r.grid.rows, r.grid.cols);
      bindScene([play.panel], r.n_people, r.battery0, `Your search · ${body.photo} · ${meta.worlds[body.world]} · battery ${body.level} · ${r.n_people} people hidden`);
      scene.setPanels([play.panel], r.grid);
      $("#pLand").disabled = false; $("#compare").classList.add("hidden");
      toast("Click a cell on the photo to fly there", 3000);
    } catch (e) { toast(e.message, 4000); } finally { loading(false); }
  };
  async function onPlayClick(cell) {
    if (!play || play.done || play.busy) return;
    play.busy = true;
    try {
      const r = await post("/api/play/step", { sid: play.sid, cell });
      if (!r.ok) { toast(r.note); return; }
      play.panel.frames.push(r.frame);
      scene.play();  // animates the new hop
      toast(r.note, 1800);
      if (r.done) finishPlay(r);
    } catch (e) { toast(e.message, 4000); } finally { play.busy = false; }
  }
  $("#pLand").onclick = async () => {
    if (!play || play.done) return;
    const r = await post(`/api/play/land/${play.sid}`, {});
    play.panel.frames[play.panel.frames.length - 1] = r.frame;
    finishPlay(r);
  };
  function finishPlay(r) {
    play.done = true; $("#pLand").disabled = true;
    const you = play.panel, n = play.n_people;
    you.frames[you.frames.length - 1] = r.frame;
    const all = [you, ...r.compare];
    const score = (p) => p.frames[p.frames.length - 1].n_found;
    $("#compare").classList.remove("hidden");
    $("#compare").innerHTML = `<div class="panel p-3 mt-2 space-y-2"><div class="text-sm font-semibold">Same photo, same battery</div>` +
      all.map((p) => `<div class="flex justify-between text-sm"><span class="flex items-center gap-2"><span class="sw" style="background:${p.color}"></span>${NICE[p.name] || p.name}</span><span class="font-mono">${score(p)} / ${n}</span></div>`).join("") +
      `<button id="replayAll" class="btn-ghost w-full mt-1">Replay all four searches</button></div>`;
    $("#replayAll").onclick = () => {
      scene.opts.showAnswer = true; scene.focus = 0;
      bindScene(all, n, play.battery0, `You vs. the rule vs. the agents · ${play.body.photo}`);
      scene.setPanels(all, play.grid); scene.play();
    };
    setTimeout(() => { scene.opts.showAnswer = true; scene.seek(scene.steps); toast(`Search over: you found ${score(you)} of ${n}`, 3500); }, 900);
  }

  // ---- boot -------------------------------------------------------------------------------------
  (async () => {
    meta = await api("/api/meta");
    fillPhotos($("#mPhoto")); fillPhotos($("#pPhoto"));
    $("#mWorldNote").textContent = WORLD_NOTE.base;
    if (meta.static) {  // static Hugging Face build: precomputed missions, play in the static world, no upload
      $("#aInfo").textContent = "This online version has no model server: analysing your own photo needs the 12 model weights (about 1 GB) and runs in the local app (see the project README). Test missions and play work here.";
      const a3 = $('#pWorld button[data-v="a3"]'); if (a3) a3.remove();
    } else if (!meta.upload) { $("#aInfo").textContent = "Upload analysis is not available on this server (model weights not installed)."; }
    const m = (location.hash || "#mission").slice(1);
    setMode(["mission", "analyze", "play"].includes(m) ? m : "mission");
    if (scene && mode === "mission") $("#mGo").click();
  })().catch((e) => toast(e.message, 5000));
})();
