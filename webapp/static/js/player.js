/* Player: one shared mission clock. t runs from 0 to `steps` (one unit = one decision of the env);
 * every view (2D maps, 3D scene, charts, scoreboard) subscribes and draws itself at time t. */
(function () {
  class Player {
    constructor() {
      this.t = 0; this.steps = 0; this.playing = false; this.speed = 1; this.stepSeconds = 0.9;
      this.subs = []; this._last = performance.now();
      const loop = (now) => {
        const dt = Math.min(0.05, (now - this._last) / 1000); this._last = now;
        if (this.playing && this.steps > 0) {
          this.t = Math.min(this.steps, this.t + (dt / this.stepSeconds) * this.speed);
          if (this.t >= this.steps) { this.playing = false; if (this.onEnd) this.onEnd(); }
        }
        this.emit();
        requestAnimationFrame(loop);
      };
      requestAnimationFrame(loop);
    }
    on(fn) { this.subs.push(fn); }
    emit() { this.subs.forEach((f) => f(this.t, this)); }
    setSteps(n, t = 0) { this.steps = n; this.t = Math.min(t, n); }
    seek(t) { this.t = Math.max(0, Math.min(this.steps, t)); }
    play() { if (this.t >= this.steps) this.t = 0; this.playing = true; }
    pause() { this.playing = false; }
    get k() { return Math.floor(this.t + 1e-6); }
  }
  window.Player = Player;
})();
