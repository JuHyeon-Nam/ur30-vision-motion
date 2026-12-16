// 좌표: base_link, m, Z 위쪽.
(function () {
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
  const mul = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const col = (R, j) => [R[0][j], R[1][j], R[2][j]];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const norm = (a) => { const n = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / n, a[1] / n, a[2] / n]; };

  class Robot3D {
    constructor(canvas) {
      this.c = canvas; this.g = canvas.getContext('2d');
      let drag = null;
      canvas.addEventListener('pointerdown', (e) => { if (e.button !== 0) return; drag = [e.clientX, e.clientY]; canvas.setPointerCapture(e.pointerId); });
      canvas.addEventListener('pointerup', () => { drag = null; });
      canvas.addEventListener('pointermove', (e) => {
        if (!drag) return;
        this.yaw -= (e.clientX - drag[0]) * 0.008;
        this.pitch = Math.max(-0.2, Math.min(1.45, this.pitch + (e.clientY - drag[1]) * 0.008));
        drag = [e.clientX, e.clientY];
      });
      canvas.addEventListener('wheel', (e) => { e.preventDefault(); this.dist = Math.max(0.6, Math.min(8, this.dist * (e.deltaY > 0 ? 1.1 : 0.9))); }, { passive: false });
      canvas.addEventListener("lostpointercapture", () => { drag = null; });
      this.reset();
    }

    reset() {
      this.center = [0.45, 0, 0.42];
      this.yaw = -2.03;
      this.pitch = 0.32;
      this.dist = 2.05;
    }

    camera() {
      const cy = Math.cos(this.yaw), sy = Math.sin(this.yaw), cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
      this.eye = add(this.center, [this.dist * cp * cy, this.dist * cp * sy, this.dist * sp]);
      this.fw = norm(sub(this.center, this.eye)); this.rt = norm(cross(this.fw, [0, 0, 1])); this.up = cross(this.rt, this.fw);
    }

    project(p) {
      const d = [p[0] - this.eye[0], p[1] - this.eye[1], p[2] - this.eye[2]];
      const z = dot(d, this.fw);
      if (z < 0.05) return null;
      const s = this.focal / z;
      return [this.w / 2 + dot(d, this.rt) * s, this.h / 2 - dot(d, this.up) * s, z];
    }

    line(a, b, color, width, dash) {
      const p = this.project(a), q = this.project(b);
      if (!p || !q) return;
      const g = this.g;
      g.strokeStyle = color; g.lineWidth = width; g.setLineDash(dash || []);
      g.beginPath(); g.moveTo(p[0], p[1]); g.lineTo(q[0], q[1]); g.stroke(); g.setLineDash([]);
    }

    dot(a, color, r) {
      const p = this.project(a); if (!p) return;
      const g = this.g; g.fillStyle = color; g.beginPath(); g.arc(p[0], p[1], r, 0, Math.PI * 2); g.fill();
    }

    poly(pts, fill, stroke) {
      const ps = pts.map((p) => this.project(p)); if (ps.some((p) => !p)) return;
      const g = this.g; g.beginPath(); ps.forEach((p, i) => (i ? g.lineTo(p[0], p[1]) : g.moveTo(p[0], p[1]))); g.closePath();
      if (fill) { g.fillStyle = fill; g.fill(); }
      if (stroke) { g.strokeStyle = stroke; g.lineWidth = 1.5; g.stroke(); }
    }

    board({ center, normal, board_x }, gap) {
      const by = cross(normal, board_x);
      const rect = (w, h, dx = 0, dy = 0) =>
        [[-1,-1], [1,-1], [1,1], [-1,1]].map(([a,b]) =>
          add(center, add(mul(board_x, dx + a*w), mul(by, dy + b*h))));
      this.poly(rect(.165, .125), "#e6eef5", "#fff");
      for (const x of [-1, 1]) {
        for (const y of [-1, 1]) this.poly(rect(.025, .025, .115*x, .0765*y), "#0a1822");
      }
      this.poly(rect(.079, .048), null, "#ca8600");
      const stop = add(center, mul(normal, gap));
      this.line(center, stop, "#fa8bb7", 3, [4, 4]);
      this.dot(center, "#fa5070", 4);
      this.dot(stop, "#73e6ae", 6);
    }

    arm(links, color, alpha) {
      this.g.globalAlpha = alpha;
      for (let i = 1; i < links.length; i++) {
        this.line(links[i-1], links[i], color, i < 4 ? 17 : 12);
      }
      for (const point of links) {
        this.dot(point, color, 11);
        this.dot(point, "#132836", 5);
      }
      this.g.globalAlpha = 1;
    }

    draw(scene, k) {
      const { links, rotations, tcp, box, standoff } = scene;
      const c = this.c, g = this.g, scale = window.devicePixelRatio || 1;
      this.w = c.clientWidth;
      this.h = c.clientHeight;
      this.focal = Math.min(this.w * 1.03, this.h * 1.38);
      const width = Math.round(this.w * scale), height = Math.round(this.h * scale);
      if (c.width !== width || c.height !== height) {
        c.width = width;
        c.height = height;
      }
      g.setTransform(scale, 0, 0, scale, 0, 0);
      g.lineCap = "round";
      g.clearRect(0, 0, this.w, this.h);
      this.camera();
      for (let i = -7; i <= 7; i++) {
        const d = i / 5;
        this.line([d, -1.4, 0], [d, 1.4, 0], "#273c48", 1);
        this.line([-1.4, d, 0], [1.4, d, 0], "#273c48", 1);
      }
      this.board(box, standoff);
      this.arm(links[0], "#a9bac8", 0.24);
      const tips = links.map((joints, i) => tcp.reduce(
        (v, offset, axis) => add(v, mul(col(rotations[i], axis), offset)), joints.at(-1)));
      for (let i = 1; i < tips.length; i++) {
        this.line(tips[i-1], tips[i], i <= k ? "#ffca60" : "#aa8547", 2.5);
      }
      this.arm(links[k], "#54dac3", 1);
      this.line(links[k].at(-1), tips[k], "#ffca60", 7);
      this.dot(tips[k], "#ffdd92", 6);
      return 1000 * dot(sub(tips[k], box.center), box.normal);
    }
  }
  window.Robot3D = Robot3D;
})();
