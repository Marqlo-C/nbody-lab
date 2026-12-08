// N-Body lab: Barnes-Hut (or exact O(n²)) gravity, kick-drift-kick leapfrog, canvas rendering.
// Units: G = 1, time in wall-clock seconds at 1× speed, distance in world units.
(() => {
  "use strict";
  const MAX = 6000;
  const THETA = 0.7;

  // ---- body storage (struct of arrays) ----
  let n = 0;
  const x = new Float64Array(MAX), y = new Float64Array(MAX);
  const vx = new Float64Array(MAX), vy = new Float64Array(MAX);
  const ax = new Float64Array(MAX), ay = new Float64Array(MAX);
  const m = new Float64Array(MAX), phi = new Float64Array(MAX);
  const size = new Float32Array(MAX), col = new Uint8Array(MAX);
  const PALETTE = ["#8fb0e6", "#e2b98f", "#eeeae1", "#f3d79a", "#b7c9ea", "#9ad0b0"];

  function add(px, py, pvx, pvy, pm, ps, pc) {
    if (n >= MAX) return -1;
    x[n] = px; y[n] = py; vx[n] = pvx; vy[n] = pvy; m[n] = pm; size[n] = ps; col[n] = pc;
    return n++;
  }

  // ---- quadtree (flat arrays, rebuilt every step) ----
  const NMAX = MAX * 6;
  const tcx = new Float64Array(NMAX), tcy = new Float64Array(NMAX), th = new Float64Array(NMAX);
  const tm = new Float64Array(NMAX), tmx = new Float64Array(NMAX), tmy = new Float64Array(NMAX);
  const tchild = new Int32Array(NMAX), tbody = new Int32Array(NMAX), tdepth = new Uint8Array(NMAX);
  let nodes = 0;
  const stack = new Int32Array(NMAX);

  function newNode(cx, cy, h, d) {
    const i = nodes++;
    tcx[i] = cx; tcy[i] = cy; th[i] = h; tdepth[i] = d;
    tm[i] = 0; tmx[i] = 0; tmy[i] = 0; tchild[i] = -1; tbody[i] = -1;
    return i;
  }
  const quad = (i, px, py) => (px >= tcx[i] ? 1 : 0) + (py >= tcy[i] ? 2 : 0);
  function split(i) {
    const h = th[i] / 2, d = tdepth[i] + 1, c = nodes;
    newNode(tcx[i] - h, tcy[i] - h, h, d); newNode(tcx[i] + h, tcy[i] - h, h, d);
    newNode(tcx[i] - h, tcy[i] + h, h, d); newNode(tcx[i] + h, tcy[i] + h, h, d);
    tchild[i] = c;
  }
  function addMass(i, b) { tm[i] += m[b]; tmx[i] += m[b] * x[b]; tmy[i] += m[b] * y[b]; }

  function buildTree() {
    let minx = Infinity, miny = Infinity, maxx = -Infinity, maxy = -Infinity;
    for (let i = 0; i < n; i++) {
      if (x[i] < minx) minx = x[i]; if (x[i] > maxx) maxx = x[i];
      if (y[i] < miny) miny = y[i]; if (y[i] > maxy) maxy = y[i];
    }
    nodes = 0;
    newNode((minx + maxx) / 2, (miny + maxy) / 2, Math.max(maxx - minx, maxy - miny) / 2 + 1e-3, 0);
    for (let b = 0; b < n; b++) {
      let i = 0;
      for (;;) {
        if (tchild[i] === -1) {
          if (tm[i] === 0) { tbody[i] = b; addMass(i, b); break; }
          if (tdepth[i] >= 40 || nodes + 4 > NMAX) { tbody[i] = -2; addMass(i, b); break; } // coincident: lump
          const old = tbody[i];
          split(i);
          tbody[i] = -1;
          if (old >= 0) addMass(tchild[i] + quad(i, x[old], y[old]), old), tbody[tchild[i] + quad(i, x[old], y[old])] = old;
        }
        addMass(i, b);
        i = tchild[i] + quad(i, x[b], y[b]);
      }
    }
    for (let i = 0; i < nodes; i++) if (tm[i] > 0) { tmx[i] /= tm[i]; tmy[i] /= tm[i]; }
  }

  let eps2 = 9;
  function forcesBH() {
    buildTree();
    const t2 = THETA * THETA;
    for (let b = 0; b < n; b++) {
      const bx = x[b], by = y[b];
      let fx = 0, fy = 0, p = 0, sp = 0;
      stack[sp++] = 0;
      while (sp) {
        const i = stack[--sp];
        if (tm[i] === 0 || tbody[i] === b) continue;
        const dx = tmx[i] - bx, dy = tmy[i] - by, d2 = dx * dx + dy * dy;
        const s = 2 * th[i];
        if (tchild[i] === -1 || s * s < t2 * d2) {
          let mm = tm[i];
          if (tbody[i] === -2 && d2 < 1e-9) continue;
          const inv = 1 / Math.sqrt(d2 + eps2), inv3 = inv * inv * inv;
          fx += mm * dx * inv3; fy += mm * dy * inv3; p -= mm * inv;
        } else {
          const c = tchild[i];
          stack[sp++] = c; stack[sp++] = c + 1; stack[sp++] = c + 2; stack[sp++] = c + 3;
        }
      }
      ax[b] = fx; ay[b] = fy; phi[b] = p;
    }
  }

  function forcesExact() {
    ax.fill(0, 0, n); ay.fill(0, 0, n); phi.fill(0, 0, n);
    for (let i = 0; i < n; i++) {
      const xi = x[i], yi = y[i], mi = m[i];
      let fx = 0, fy = 0, p = 0;
      for (let j = i + 1; j < n; j++) {
        const dx = x[j] - xi, dy = y[j] - yi;
        const inv = 1 / Math.sqrt(dx * dx + dy * dy + eps2), inv3 = inv * inv * inv;
        const mj = m[j];
        fx += mj * dx * inv3; fy += mj * dy * inv3; p -= mj * inv;
        ax[j] -= mi * dx * inv3; ay[j] -= mi * dy * inv3; phi[j] -= mi * inv;
      }
      ax[i] += fx; ay[i] += fy; phi[i] += p;
    }
  }

  let mode = "bh";
  const forces = () => (mode === "bh" ? forcesBH() : forcesExact());

  function step(dt) {
    const h = dt / 2;
    for (let i = 0; i < n; i++) { vx[i] += ax[i] * h; vy[i] += ay[i] * h; x[i] += vx[i] * dt; y[i] += vy[i] * dt; }
    forces();
    for (let i = 0; i < n; i++) { vx[i] += ax[i] * h; vy[i] += ay[i] * h; }
  }

  function energy() {
    let k = 0, u = 0;
    for (let i = 0; i < n; i++) { k += 0.5 * m[i] * (vx[i] * vx[i] + vy[i] * vy[i]); u += 0.5 * m[i] * phi[i]; }
    return k + u;
  }

  // ---- presets ----
  const rand = (a, b) => a + Math.random() * (b - a);
  const PRESETS = {
    solar: {
      extent: 470, eps: 1, sub: 3, launchM: 3e4, counted: true,
      make(N) {
        const M = 1e6;
        add(0, 0, 0, 0, M, 9, 3);
        const planets = [[40, 20, 2.2], [60, 300, 3], [85, 350, 3.2], [118, 40, 2.6], [215, 9000, 5.2], [300, 3000, 4.6], [385, 600, 3.6], [455, 700, 3.6]];
        for (const [r, pm, ps] of planets) {
          const a = rand(0, 6.283), v = Math.sqrt(M / r);
          add(r * Math.cos(a), r * Math.sin(a), -v * Math.sin(a), v * Math.cos(a), pm, ps, 2);
        }
        for (let k = 0; k < N - 9; k++) {
          const r = rand(140, 178), a = rand(0, 6.283), v = Math.sqrt(M / r) * rand(.98, 1.02);
          add(r * Math.cos(a), r * Math.sin(a), -v * Math.sin(a), v * Math.cos(a), 0.05, 1.1, k % 7 ? 0 : 4);
        }
      }
    },
    eight: {
      extent: 170, eps: 0.01, sub: 16, launchM: 4e5, counted: false,
      make() {
        const S = 150, M = 3.75e6, k = Math.sqrt(M / S);
        const px = 0.97000436 * S, py = -0.24308753 * S, v3x = -0.93240737 * k, v3y = -0.86473146 * k;
        add(px, py, -v3x / 2, -v3y / 2, M, 6, 0);
        add(-px, -py, -v3x / 2, -v3y / 2, M, 6, 1);
        add(0, 0, v3x, v3y, M, 6, 2);
      }
    },
    galaxy: {
      extent: 450, eps: 4, sub: 2, launchM: 6e4, counted: true,
      make(N) {
        const M = 3e5, per = Math.floor((N - 2) / 2), dm = (0.08 * M) / per;
        const gal = (cx, cy, cvx, cvy, spin, c) => {
          add(cx, cy, cvx, cvy, M, 6, c === 0 ? 4 : 3);
          for (let k = 0; k < per; k++) {
            const r = 22 + 150 * Math.pow(Math.random(), 1.4), a = rand(0, 6.283), v = Math.sqrt(M / Math.sqrt(r * r + eps2)) * spin;
            add(cx + r * Math.cos(a), cy + r * Math.sin(a), cvx - v * Math.sin(a), cvy + v * Math.cos(a), dm, 1.1, c);
          }
        };
        gal(-280, -80, 17, 3, 1, 0);
        gal(280, 80, -17, -3, -1, 1);
      }
    },
    cloud: {
      extent: 300, eps: 6, sub: 2, launchM: 4e4, counted: true,
      make(N) {
        const M = 2e5, R = 250, dm = M / N, w = 0.5 * Math.sqrt(M / (R * R * R));
        for (let k = 0; k < N; k++) {
          const r = R * Math.sqrt(Math.random()), a = rand(0, 6.283);
          const px = r * Math.cos(a), py = r * Math.sin(a);
          add(px, py, -w * py, w * px, dm, 1.2, k % 5 ? 0 : (k % 2 ? 1 : 2));
        }
      }
    }
  };

  // ---- DOM ----
  const canvas = document.getElementById("sim");
  const ctx = canvas.getContext("2d");
  const statsEl = document.getElementById("stats");
  const $ = (s) => document.querySelector(s);
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;

  let W = 0, H = 0, dpr = 1;
  let camX = 0, camY = 0, zoom = 1;
  let preset = "galaxy", count = 2000, speed = 1, running = !reduced, showTree = false, trails = true;
  let E0 = 0, drift = 0, fps = 60, stepMs = 0, needClear = true;

  function resize() {
    const r = canvas.getBoundingClientRect();
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    W = r.width; H = r.height;
    canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    needClear = true;
  }

  function load(name) {
    preset = name;
    const P = PRESETS[name];
    n = 0; eps2 = P.eps * P.eps;
    P.make(count);
    // remove net momentum so the system stays centred
    let px = 0, py = 0, mt = 0, cx = 0, cy = 0;
    for (let i = 0; i < n; i++) { px += m[i] * vx[i]; py += m[i] * vy[i]; cx += m[i] * x[i]; cy += m[i] * y[i]; mt += m[i]; }
    for (let i = 0; i < n; i++) { vx[i] -= px / mt; vy[i] -= py / mt; x[i] -= cx / mt; y[i] -= cy / mt; }
    camX = 0; camY = 0; zoom = Math.min(W, H) / (2.15 * P.extent);
    forces(); E0 = energy(); drift = 0;
    needClear = true;
    document.querySelectorAll(".chip").forEach((c) => c.classList.toggle("on", c.dataset.preset === name));
    $("#count").disabled = !P.counted;
    $("#count").closest(".ctl-range").classList.toggle("off", !P.counted);
  }

  const toScreen = (wx, wy) => [(wx - camX) * zoom + W / 2, (wy - camY) * zoom + H / 2];
  const toWorld = (sx, sy) => [(sx - W / 2) / zoom + camX, (sy - H / 2) / zoom + camY];

  // ---- rendering ----
  const glowCache = {};
  function glow(c) {
    if (glowCache[c]) return glowCache[c];
    const g = document.createElement("canvas"); g.width = g.height = 64;
    const gx = g.getContext("2d"), rg = gx.createRadialGradient(32, 32, 0, 32, 32, 32);
    rg.addColorStop(0, "#fff"); rg.addColorStop(0.18, c); rg.addColorStop(0.45, c + "55"); rg.addColorStop(1, c + "00");
    gx.fillStyle = rg; gx.fillRect(0, 0, 64, 64);
    return (glowCache[c] = g);
  }

  function draw() {
    ctx.globalCompositeOperation = "source-over";
    if (needClear || !trails || showTree) { ctx.fillStyle = "#12110f"; ctx.fillRect(0, 0, W, H); needClear = false; }
    else { ctx.fillStyle = "rgba(18,17,15,0.16)"; ctx.fillRect(0, 0, W, H); }

    if (showTree) {
      if (mode !== "bh") buildTree();
      ctx.strokeStyle = "rgba(143,176,230,0.22)"; ctx.lineWidth = 1;
      ctx.beginPath();
      for (let i = 0; i < nodes; i++) {
        if (tchild[i] === -1) continue;
        const [sx, sy] = toScreen(tcx[i], tcy[i]), h = th[i] * zoom;
        if (h < 1.5) continue;
        ctx.moveTo(sx - h, sy); ctx.lineTo(sx + h, sy); ctx.moveTo(sx, sy - h); ctx.lineTo(sx, sy + h);
      }
      const [rx, ry] = toScreen(tcx[0], tcy[0]), rh = th[0] * zoom;
      ctx.rect(rx - rh, ry - rh, 2 * rh, 2 * rh);
      ctx.stroke();
    }

    ctx.globalCompositeOperation = "lighter";
    const zs = Math.max(0.6, Math.min(1.6, Math.sqrt(zoom)));
    for (let c = 0; c < PALETTE.length; c++) {
      ctx.fillStyle = PALETTE[c];
      ctx.globalAlpha = 0.85;
      for (let i = 0; i < n; i++) {
        if (col[i] !== c || size[i] > 2.5) continue;
        const sx = (x[i] - camX) * zoom + W / 2, sy = (y[i] - camY) * zoom + H / 2;
        if (sx < -4 || sy < -4 || sx > W + 4 || sy > H + 4) continue;
        const s = size[i] * zs;
        ctx.fillRect(sx - s / 2, sy - s / 2, s, s);
      }
    }
    ctx.globalAlpha = 1;
    for (let i = 0; i < n; i++) {
      if (size[i] <= 2.5) continue;
      const [sx, sy] = toScreen(x[i], y[i]), s = size[i] * 3.2 * zs;
      ctx.drawImage(glow(PALETTE[col[i]]), sx - s, sy - s, 2 * s, 2 * s);
    }
    ctx.globalCompositeOperation = "source-over";

    if (drag && drag.moved) {
      ctx.strokeStyle = "rgba(238,234,225,.7)"; ctx.lineWidth = 1.5; ctx.setLineDash([4, 4]);
      ctx.beginPath(); ctx.moveTo(drag.sx, drag.sy); ctx.lineTo(drag.ex, drag.ey); ctx.stroke(); ctx.setLineDash([]);
      ctx.fillStyle = "#eeeae1"; ctx.beginPath(); ctx.arc(drag.sx, drag.sy, 4, 0, 7); ctx.fill();
    }
  }

  function renderStats() {
    const d = drift * 100, dc = Math.abs(d) < 1 ? "good" : "warn";
    const fc = fps >= 50 ? "good" : "warn";
    statsEl.innerHTML =
      `<span class="k">solver </span>${mode === "bh" ? "Barnes-Hut θ=" + THETA : "exact O(n²)"}\n` +
      `<span class="k">bodies </span>${n}\n` +
      `<span class="k">fps    </span><span class="${fc}">${fps.toFixed(0)}</span>\n` +
      `<span class="k">step   </span>${stepMs.toFixed(1)} ms\n` +
      `<span class="k">ΔE     </span><span class="${dc}">${(d >= 0 ? "+" : "") + d.toFixed(3)}%</span>`;
  }

  // ---- loop ----
  let last = performance.now(), acc = 0, frames = 0, visible = true, statT = 0;
  function frame(now) {
    const dtw = now - last; last = now;
    acc += dtw; frames++;
    if (acc >= 500) { fps = (frames * 1000) / acc; acc = 0; frames = 0; }
    if (running && visible) {
      const P = PRESETS[preset];
      const subs = Math.max(1, Math.ceil(P.sub * speed));
      const t0 = performance.now();
      const h = (speed / 60) / subs;
      for (let s = 0; s < subs; s++) step(h);
      stepMs = (performance.now() - t0) / subs;
      if (E0 !== 0) drift = (energy() - E0) / Math.abs(E0);
    }
    if (visible) draw();
    if (now - statT > 200) { renderStats(); statT = now; }
    requestAnimationFrame(frame);
  }

  // ---- input ----
  let drag = null;
  const pts = new Map();
  let pinch = null;
  const local = (e) => { const r = canvas.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };

  canvas.addEventListener("pointerdown", (e) => {
    canvas.setPointerCapture(e.pointerId);
    const [sx, sy] = local(e);
    pts.set(e.pointerId, [sx, sy]);
    if (pts.size === 2) {
      drag = null;
      const [a, b] = [...pts.values()];
      pinch = { d: Math.hypot(a[0] - b[0], a[1] - b[1]), zoom };
    } else if (pts.size === 1) {
      drag = { sx, sy, ex: sx, ey: sy, moved: false };
    }
  });
  canvas.addEventListener("pointermove", (e) => {
    if (!pts.has(e.pointerId)) return;
    const [sx, sy] = local(e);
    pts.set(e.pointerId, [sx, sy]);
    if (pinch && pts.size === 2) {
      const [a, b] = [...pts.values()];
      const mx = (a[0] + b[0]) / 2, my = (a[1] + b[1]) / 2;
      zoomAt(mx, my, (pinch.zoom * Math.hypot(a[0] - b[0], a[1] - b[1])) / pinch.d / zoom);
    } else if (drag) {
      drag.ex = sx; drag.ey = sy;
      if (Math.hypot(sx - drag.sx, sy - drag.sy) > 4) drag.moved = true;
      if (!running) draw();
    }
  });
  const up = (e) => {
    pts.delete(e.pointerId);
    if (pts.size < 2) pinch = null;
    if (drag && e.type === "pointerup") {
      const [wx, wy] = toWorld(drag.sx, drag.sy);
      const k = 1.6 / zoom;
      const P = PRESETS[preset];
      add(wx, wy, (drag.ex - drag.sx) * k, (drag.ey - drag.sy) * k, P.launchM, 4.4, 5);
      forces(); E0 = energy(); drift = 0;
      if (!running) draw();
    }
    drag = null;
  };
  canvas.addEventListener("pointerup", up);
  canvas.addEventListener("pointercancel", up);

  function zoomAt(sx, sy, f) {
    const [wx, wy] = toWorld(sx, sy);
    zoom = Math.max(0.05, Math.min(20, zoom * f));
    camX = wx - (sx - W / 2) / zoom; camY = wy - (sy - H / 2) / zoom;
    needClear = true;
    if (!running) draw();
  }
  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    const [sx, sy] = local(e);
    zoomAt(sx, sy, Math.exp(-e.deltaY * 0.0015));
  }, { passive: false });

  // ---- controls ----
  const playBtn = $("#play");
  const setRunning = (r) => { running = r; playBtn.textContent = r ? "❚❚" : "▶"; playBtn.setAttribute("aria-label", r ? "Pause" : "Play"); };
  playBtn.addEventListener("click", () => setRunning(!running));
  document.querySelectorAll(".chip").forEach((c) => c.addEventListener("click", () => load(c.dataset.preset)));
  $("#speed").addEventListener("input", (e) => { speed = +e.target.value; $("#speed-v").textContent = speed + "×"; });
  $("#count").addEventListener("input", (e) => { $("#count-v").textContent = e.target.value; });
  $("#count").addEventListener("change", (e) => { count = +e.target.value; load(preset); });
  const setMode = (md) => {
    mode = md;
    document.querySelectorAll(".seg-b").forEach((b) => b.classList.toggle("on", b.dataset.mode === md));
    forces(); E0 = energy(); drift = 0;
  };
  document.querySelectorAll(".seg-b").forEach((b) => b.addEventListener("click", () => setMode(b.dataset.mode)));
  const toggle = (id, v) => { const b = $(id); b.classList.toggle("on", v); b.setAttribute("aria-pressed", v); needClear = true; };
  $("#tree").addEventListener("click", () => toggle("#tree", (showTree = !showTree)));
  $("#trails").addEventListener("click", () => toggle("#trails", (trails = !trails)));
  window.addEventListener("keydown", (e) => {
    if (e.target.closest && e.target.closest("input, button")) { if (e.key !== "q" && e.key !== "t") return; }
    if (e.key === " ") { e.preventDefault(); setRunning(!running); }
    else if (e.key === "q" || e.key === "Q") toggle("#tree", (showTree = !showTree));
    else if (e.key === "t" || e.key === "T") toggle("#trails", (trails = !trails));
  });

  new IntersectionObserver((es) => { visible = es[0].isIntersecting; }).observe(canvas);
  new ResizeObserver(() => { const oz = zoom, ow = Math.min(W, H); resize(); if (ow) zoom = oz * Math.min(W, H) / ow; draw(); }).observe(canvas);

  resize();
  load(preset);
  setRunning(running);
  draw(); renderStats();
  requestAnimationFrame(frame);
})();
