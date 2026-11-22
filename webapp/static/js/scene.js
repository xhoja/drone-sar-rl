/* MissionScene: the 3D view of a search (Three.js r128, global THREE + THREE.OrbitControls).
 *
 * World units: one grid cell = 1. Cell (row r, col c) sits at x = c, z = r; the photo is the ground.
 * Belief = the height of a translucent column over each unvisited cell ("height = probability", never terrain).
 * Each strategy is a small drone that flies its recorded route: cruise between cells, drop low to look
 * (scan cone), climb high for a block scan (altitude world). Tiles show what the focused drone saw:
 * green = person found, red = false alarm, white = nothing. Found people get a green beacon; with
 * "show answer" on, people the drone has not found are white rings (the drone does not see them).
 */
(function () {
  const CRUISE = 1.25, LOW = 0.42, SCAN_ALT = 2.6, COL_MAX = 2.2;

  function textSprite(text, color) {
    const c = document.createElement("canvas"); c.width = 256; c.height = 96;
    const g = c.getContext("2d");
    g.font = "bold 56px Inter, sans-serif"; g.textAlign = "center"; g.textBaseline = "middle";
    g.lineWidth = 10; g.strokeStyle = "rgba(0,0,0,0.85)"; g.strokeText(text, 128, 48);
    g.fillStyle = color; g.fillText(text, 128, 48);
    const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(c), depthTest: false, transparent: true }));
    s.scale.set(0.9, 0.34, 1); s.renderOrder = 10;
    return s;
  }

  function makeDrone(color) {
    const g = new THREE.Group();
    const col = new THREE.Color(color);
    const body = new THREE.Mesh(new THREE.BoxGeometry(0.26, 0.08, 0.26),
      new THREE.MeshStandardMaterial({ color: 0x1c1f24, metalness: 0.6, roughness: 0.35 }));
    g.add(body);
    const shell = new THREE.Mesh(new THREE.SphereGeometry(0.1, 16, 10, 0, Math.PI * 2, 0, Math.PI / 2),
      new THREE.MeshStandardMaterial({ color: col, emissive: col, emissiveIntensity: 0.35, metalness: 0.3, roughness: 0.4 }));
    shell.position.y = 0.035; g.add(shell);
    const armMat = new THREE.MeshStandardMaterial({ color: 0x2b2f36, metalness: 0.5, roughness: 0.5 });
    const rotorMat = new THREE.MeshBasicMaterial({ color: col, transparent: true, opacity: 0.55, side: THREE.DoubleSide });
    g.userData.rotors = [];
    for (const [dx, dz] of [[1, 1], [1, -1], [-1, 1], [-1, -1]]) {
      const arm = new THREE.Mesh(new THREE.BoxGeometry(0.3, 0.025, 0.035), armMat);
      arm.position.set(dx * 0.1, 0, dz * 0.1); arm.rotation.y = Math.atan2(-dz, dx);
      g.add(arm);
      const rotor = new THREE.Mesh(new THREE.CircleGeometry(0.11, 20), rotorMat);
      rotor.rotation.x = -Math.PI / 2; rotor.position.set(dx * 0.2, 0.05, dz * 0.2);
      g.add(rotor); g.userData.rotors.push(rotor);
    }
    const led = new THREE.PointLight(col, 0.9, 1.6); led.position.y = -0.1; g.add(led);
    const cone = new THREE.Mesh(new THREE.ConeGeometry(0.42, 1, 24, 1, true),
      new THREE.MeshBasicMaterial({ color: col, transparent: true, opacity: 0.0, side: THREE.DoubleSide, depthWrite: false }));
    g.add(cone); g.userData.cone = cone;
    g.scale.setScalar(1.25);
    return g;
  }

  class MissionScene {
    constructor(container, opts = {}) {
      this.el = container;
      this.opts = Object.assign({ autoRotate: false, showAnswer: true, stepSeconds: 0.85 }, opts);
      this.R = 6; this.C = 8;
      this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
      this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
      this.renderer.outputEncoding = THREE.sRGBEncoding;
      container.appendChild(this.renderer.domElement);
      this.scene = new THREE.Scene();
      this.scene.fog = new THREE.Fog(0x0b1020, 14, 34);
      this.camera = new THREE.PerspectiveCamera(42, 1, 0.05, 200);
      this.controls = new THREE.OrbitControls(this.camera, this.renderer.domElement);
      this.controls.enableDamping = true; this.controls.maxPolarAngle = Math.PI * 0.49;
      this.controls.minDistance = 3; this.controls.maxDistance = 22;
      this.controls.autoRotate = this.opts.autoRotate; this.controls.autoRotateSpeed = 0.5;
      this.scene.add(new THREE.HemisphereLight(0xcfe3ff, 0x1a1f2b, 0.85));
      const sun = new THREE.DirectionalLight(0xffffff, 0.7); sun.position.set(6, 10, 4); this.scene.add(sun);
      this.world = new THREE.Group(); this.scene.add(this.world);
      this.layers = {};
      this.panels = []; this.focus = 0; this.t = 0; this.playing = false; this.speed = 1;
      this.onStep = null; this._lastK = -1; this.clock = new THREE.Clock();
      this.raycaster = new THREE.Raycaster(); this.onCellClick = null;
      this.renderer.domElement.addEventListener("pointerdown", (e) => { this._down = [e.clientX, e.clientY]; });
      this.renderer.domElement.addEventListener("pointerup", (e) => this._click(e));
      new ResizeObserver(() => this.resize()).observe(container);
      this.resize(); this.view("orbit");
      this._loop();
    }

    resize() {
      const w = this.el.clientWidth || 600, h = this.el.clientHeight || 400;
      this.renderer.setSize(w, h, false); this.camera.aspect = w / h; this.camera.updateProjectionMatrix();
    }

    centre() { return new THREE.Vector3((this.C - 1) / 2, 0, (this.R - 1) / 2); }

    view(kind) {
      const c = this.centre();
      this.controls.target.copy(c); this.followDrone = kind === "follow";
      if (kind === "top") this.camera.position.set(c.x, 11.5, c.z + 0.01);
      else if (kind === "orbit") this.camera.position.set(c.x - 4.5, 6.2, c.z + 8.5);
      this.controls.update();
    }

    _clear(name) {
      const g = this.layers[name];
      if (g) { this.world.remove(g); g.traverse((o) => { o.geometry && o.geometry.dispose(); }); }
      this.layers[name] = new THREE.Group(); this.world.add(this.layers[name]); return this.layers[name];
    }

    /* ground: photo + grid + home pad */
    setPhoto(url, rows = 6, cols = 8) {
      this.R = rows; this.C = cols;
      const g = this._clear("ground");
      const tex = new THREE.TextureLoader().load(url);
      tex.anisotropy = 8; tex.encoding = THREE.sRGBEncoding;
      const plane = new THREE.Mesh(new THREE.PlaneGeometry(cols, rows), new THREE.MeshStandardMaterial({ map: tex, roughness: 1 }));
      plane.rotation.x = -Math.PI / 2; plane.position.set((cols - 1) / 2, 0, (rows - 1) / 2); plane.name = "groundPlane";
      g.add(plane); this.groundPlane = plane;
      const base = new THREE.Mesh(new THREE.BoxGeometry(cols + 0.3, 0.12, rows + 0.3), new THREE.MeshStandardMaterial({ color: 0x141a26 }));
      base.position.set((cols - 1) / 2, -0.065, (rows - 1) / 2); g.add(base);
      const pts = [];
      for (let r = 0; r <= rows; r++) pts.push(new THREE.Vector3(-0.5, 0.004, r - 0.5), new THREE.Vector3(cols - 0.5, 0.004, r - 0.5));
      for (let c = 0; c <= cols; c++) pts.push(new THREE.Vector3(c - 0.5, 0.004, -0.5), new THREE.Vector3(c - 0.5, 0.004, rows - 0.5));
      g.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(pts),
        new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.28 })));
      const pad = new THREE.Mesh(new THREE.CylinderGeometry(0.22, 0.26, 0.06, 6), new THREE.MeshStandardMaterial({ color: 0xf2f4f8, emissive: 0x334155 }));
      pad.position.set(-0.5, 0.03, -0.5); g.add(pad);
      const h = textSprite("HOME", "#f8fafc"); h.position.set(-0.5, 0.45, -0.95); h.scale.set(0.7, 0.26, 1); g.add(h);
      this._buildColumns(); this.view(this.followDrone ? "follow" : "orbit");
    }

    _buildColumns() {
      const g = this._clear("columns");
      this.columns = []; this.tiles = [];
      const tg = this._clear("tiles");
      for (let r = 0; r < this.R; r++) for (let c = 0; c < this.C; c++) {
        const m = new THREE.Mesh(new THREE.BoxGeometry(0.78, 1, 0.78),
          new THREE.MeshStandardMaterial({ color: 0xffd23f, emissive: 0xffb000, emissiveIntensity: 0.25, transparent: true, opacity: 0.42, depthWrite: false }));
        m.position.set(c, 0.5, r); m.scale.y = 0.001; m.userData.h = 0.001; g.add(m); this.columns.push(m);
        const t = new THREE.Mesh(new THREE.PlaneGeometry(0.96, 0.96), new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0, depthWrite: false }));
        t.rotation.x = -Math.PI / 2; t.position.set(c, 0.012, r); tg.add(t); this.tiles.push(t);
      }
    }

    /* columns follow a belief vector (heights eased in the render loop) */
    setBelief(belief, visited = []) {
      if (!this.columns) return;
      const vis = new Set(visited);
      const mx = Math.max(0.25, ...belief.filter((_, i) => !vis.has(i)));
      belief.forEach((b, i) => { this.columns[i].userData.h = vis.has(i) ? 0.001 : Math.max(0.02, (b / mx) * COL_MAX); });
    }

    setTiles(visited = [], fired = [], hit = [], extra = {}) {
      if (!this.tiles) return;
      const f = new Set(fired), h = new Set(hit), v = new Set(visited);
      this.tiles.forEach((t, i) => {
        const m = t.material;
        if (extra.detect && extra.detect.has(i)) { m.color.set(0xff8a1f); m.opacity = 0.5; return; }
        if (!v.has(i)) { m.opacity = 0; return; }
        if (f.has(i)) { m.color.set(h.has(i) ? 0x2ee88a : 0xff4d4d); m.opacity = 0.5; }
        else { m.color.set(0xffffff); m.opacity = 0.22; }
      });
    }

    setPeople(people = [], found = [], showAnswer = true) {
      const g = this._clear("people");
      people.forEach((cells, p) => {
        const isFound = !!found[p];
        if (!isFound && !showAnswer) return;
        cells.forEach((a) => {
          const r = Math.floor(a / this.C), c = a % this.C;
          if (isFound) {
            const beam = new THREE.Mesh(new THREE.CylinderGeometry(0.07, 0.07, 1.6, 12, 1, true),
              new THREE.MeshBasicMaterial({ color: 0x2ee88a, transparent: true, opacity: 0.55, side: THREE.DoubleSide, depthWrite: false }));
            beam.position.set(c, 0.8, r); g.add(beam);
            const orb = new THREE.Mesh(new THREE.SphereGeometry(0.1, 16, 12), new THREE.MeshBasicMaterial({ color: 0x9dffc9 }));
            orb.position.set(c, 1.65, r); g.add(orb);
          }
          const ring = new THREE.Mesh(new THREE.RingGeometry(0.3, 0.38, 32),
            new THREE.MeshBasicMaterial({ color: isFound ? 0x2ee88a : 0xffffff, transparent: true, opacity: isFound ? 0.95 : 0.8, side: THREE.DoubleSide, depthWrite: false }));
          ring.rotation.x = -Math.PI / 2; ring.position.set(c, 0.02, r); ring.userData.pulse = !isFound; g.add(ring);
        });
      });
    }

    setScans(scanned = [], q = []) {
      const g = this._clear("scans");
      const bc = this.C / 2;
      scanned.forEach((j) => {
        const br = Math.floor(j / bc), bcol = j % bc;
        const x = 2 * bcol + 0.5, z = 2 * br + 0.5;
        const box = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(1.94, 0.25, 1.94)),
          new THREE.LineBasicMaterial({ color: 0x22d3ee }));
        box.position.set(x, 0.13, z); g.add(box);
        const s = textSprite((q[j] ?? 0).toFixed(2), "#22d3ee"); s.position.set(x, 0.55, z); g.add(s);
      });
    }

    /* panels: [{name, color, frames:[{pos:[r,c], path, ...}]}] as returned by /api/search */
    setPanels(panels, grid) {
      const g = this._clear("drones");
      this._clear("trails");
      this.grid = grid; this.panels = panels; this.t = 0; this._lastK = -1;
      this.drones = panels.map((p, i) => {
        const d = makeDrone(p.color); g.add(d);
        const trail = new THREE.Line(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: p.color, transparent: true, opacity: 0.95 }));
        this.layers.trails.add(trail);
        return { mesh: d, trail, offset: (i - (panels.length - 1) / 2) * 0.16, alt: CRUISE + i * 0.22 };
      });
      this.focus = Math.min(this.focus, panels.length - 1);
      this._applyStep(0, true);
    }

    get steps() { return this.panels.length ? Math.max(...this.panels.map((p) => p.frames.length)) - 1 : 0; }

    _target(frame, prevFrame) {
      // world position of the drone after `frame` (scan -> above the block centre, high)
      const n = this.R * this.C;
      const a = frame.path.length ? frame.path[frame.path.length - 1] : null;
      const scan = a !== null && a >= n && frame.path.length !== (prevFrame ? prevFrame.path.length : -1);
      return { x: frame.pos[1], z: frame.pos[0], y: frame.path.length === 0 ? 0.08 : (scan ? SCAN_ALT : LOW), scan };
    }

    _applyStep(k, force) {
      if (!this.panels.length) return;
      if (k === this._lastK && !force) return;
      this._lastK = k;
      const p = this.panels[this.focus];
      const fr = p.frames[Math.min(k, p.frames.length - 1)];
      this.setBelief(fr.belief, fr.visited);
      this.setTiles(fr.visited, fr.fired, fr.hit, this.extraTiles || {});
      this.setPeople(fr.people || [], fr.found || [], this.opts.showAnswer);
      this.setScans(fr.scanned || [], fr.scan_q || []);
      if (this.onStep) this.onStep(k, this.panels.map((q) => q.frames[Math.min(k, q.frames.length - 1)]));
    }

    /* driven by an external clock (Player): only rebuild layers when the step changes */
    setTime(t) { this.t = Math.max(0, Math.min(this.steps, t)); this._applyStep(Math.floor(this.t + 0.02)); }
    seek(t) { this.t = Math.max(0, Math.min(this.steps, t)); this._applyStep(Math.round(this.t), true); }
    play() { if (this.t >= this.steps) this.seek(0); this.playing = true; }
    pause() { this.playing = false; }
    setFocus(i) { this.focus = i; this._applyStep(Math.round(this.t), true); }

    _dronePose(d, frames, t) {
      const last = frames.length - 1;
      const k = Math.min(Math.floor(t), last), u = Math.min(1, t - k);
      const A = this._target(frames[k], frames[k - 1]);
      if (k >= last) return { x: A.x, y: A.y, z: A.z, u: 1, scan: A.scan, done: true };
      const B = this._target(frames[k + 1], frames[k]);
      const e = u < 0.5 ? 2 * u * u : 1 - Math.pow(-2 * u + 2, 2) / 2;  // ease in-out
      const peak = Math.max(A.y, B.y, d.alt);
      const y = A.y + (B.y - A.y) * e + Math.max(0, peak - Math.max(A.y, B.y)) * Math.sin(Math.PI * u);  // arc over the hop
      return { x: A.x + (B.x - A.x) * e, y, z: A.z + (B.z - A.z) * e, u, scan: B.scan, done: false };
    }

    _updateDrones(dt) {
      if (!this.drones) return;
      const time = this.clock.elapsedTime;
      this.drones.forEach((d, i) => {
        const frames = this.panels[i].frames;
        const pose = this._dronePose(d, frames, this.t);
        const m = d.mesh;
        const prev = m.position.clone();
        m.position.set(pose.x + d.offset, pose.y + 0.04 * Math.sin(time * 3 + i), pose.z + d.offset * 0.6);
        const v = m.position.clone().sub(prev);
        if (v.lengthSq() > 1e-6) m.rotation.y = Math.atan2(v.x, v.z);
        m.rotation.z = -Math.min(0.35, v.x * 8) * 0.5; m.rotation.x = Math.min(0.35, v.z * 8) * 0.5;
        m.userData.rotors.forEach((r, j) => (r.rotation.z += (j % 2 ? 1 : -1) * dt * 40));
        // scan cone while looking (near a cell, low) and a wider cyan cone for block scans
        const near = pose.u < 0.12 || pose.u > 0.88 || pose.done;
        const cone = m.userData.cone;
        const h = Math.max(0.05, m.position.y / m.scale.y);
        cone.scale.set(pose.scan ? 2.6 : 1, h, pose.scan ? 2.6 : 1); cone.position.y = -h / 2;
        cone.material.opacity = near && m.position.y > 0.2 ? (i === this.focus ? 0.22 : 0.1) * (0.75 + 0.25 * Math.sin(time * 8)) : 0;
        cone.material.color.set(pose.scan ? 0x22d3ee : this.panels[i].color);
        // trail along the ground under the route so far
        const kk = Math.min(Math.floor(this.t), frames.length - 1);
        const pts = [new THREE.Vector3(-0.5 + d.offset, 0.06 + i * 0.01, -0.5 + d.offset * 0.6)];
        for (let s = 1; s <= kk; s++) pts.push(new THREE.Vector3(frames[s].pos[1] + d.offset, 0.06 + i * 0.01, frames[s].pos[0] + d.offset * 0.6));
        pts.push(new THREE.Vector3(m.position.x, 0.06 + i * 0.01, m.position.z));
        d.trail.geometry.dispose(); d.trail.geometry = new THREE.BufferGeometry().setFromPoints(pts);
        d.mesh.visible = !this.hideOthers || i === this.focus; d.trail.visible = d.mesh.visible;
      });
      if (this.followDrone && this.drones[this.focus]) {
        const m = this.drones[this.focus].mesh.position;
        this.controls.target.lerp(new THREE.Vector3(m.x, 0, m.z), 0.08);
      }
    }

    _loop() {
      requestAnimationFrame(() => this._loop());
      const dt = Math.min(0.05, this.clock.getDelta());
      if (this.playing && !this.external && this.panels.length) {
        this.t += (dt / this.opts.stepSeconds) * this.speed;
        if (this.t >= this.steps) { this.t = this.steps; this.playing = false; if (this.onEnd) this.onEnd(); }
        this._applyStep(Math.floor(this.t + 0.02));
      }
      if (this.columns) this.columns.forEach((c) => {
        const h = c.scale.y + (c.userData.h - c.scale.y) * Math.min(1, dt * 6);
        c.scale.y = h; c.position.y = h / 2;
      });
      const time = this.clock.elapsedTime;
      if (this.layers.people) this.layers.people.children.forEach((o) => { if (o.userData.pulse) o.material.opacity = 0.45 + 0.35 * Math.sin(time * 3); });
      this._updateDrones(dt);
      this.controls.update();
      this.renderer.render(this.scene, this.camera);
    }

    _click(e) {
      if (!this.onCellClick || !this.groundPlane || !this._down) return;
      if (Math.hypot(e.clientX - this._down[0], e.clientY - this._down[1]) > 6) return;  // a drag, not a click
      const r = this.renderer.domElement.getBoundingClientRect();
      const ndc = new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
      this.raycaster.setFromCamera(ndc, this.camera);
      const hits = this.raycaster.intersectObjects([this.groundPlane, ...(this.columns || [])]);
      if (!hits.length) return;
      const p = hits[0].point;
      const c = Math.round(p.x), row = Math.round(p.z);
      if (c < 0 || c >= this.C || row < 0 || row >= this.R) return;
      this.onCellClick(row * this.C + c);
    }
  }

  window.MissionScene = MissionScene;
})();
