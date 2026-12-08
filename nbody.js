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
  const overlay = document.getElementById("overlay");
  const octx = overlay.getContext("2d");
  const statsEl = document.getElementById("stats");
  const $ = (s) => document.querySelector(s);
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const coarse = matchMedia("(pointer: coarse)").matches;

  let W = 0, H = 0, dpr = 1;
  let camX = 0, camY = 0, zoom = 1;
  let preset = "galaxy", count = 2000, speed = 1, running = !reduced, showTree = false, trails = true;
  let quality = coarse ? "low" : "high";
  let E0 = 0, drift = 0, fps = 60, stepMs = 0, needClear = true, vRef = 1;

  const gl = canvas.getContext("webgl2", { antialias: false, alpha: false, premultipliedAlpha: false });
  const ctx = gl ? null : canvas.getContext("2d");
  const R = gl ? makeGL(gl) : null;

  function resize() {
    const r = canvas.getBoundingClientRect();
    const cap = quality === "high" ? 2 : 1;
    dpr = Math.min(window.devicePixelRatio || 1, cap);
    W = r.width; H = r.height;
    canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
    const od = Math.min(window.devicePixelRatio || 1, 2);
    overlay.width = Math.round(W * od); overlay.height = Math.round(H * od);
    octx.setTransform(od, 0, 0, od, 0, 0);
    if (ctx) ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    if (R) R.resize(canvas.width, canvas.height);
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
    // reference speed (median) for colour-by-speed
    const sp = [];
    for (let i = 0; i < n; i++) sp.push(Math.hypot(vx[i], vy[i]));
    sp.sort((a, b) => a - b);
    vRef = sp[sp.length >> 1] || 1;
    camX = 0; camY = 0; zoom = Math.min(W, H) / (2.15 * P.extent);
    forces(); E0 = energy(); drift = 0;
    needClear = true;
    document.querySelectorAll(".chip").forEach((c) => c.classList.toggle("on", c.dataset.preset === name));
    $("#count").disabled = !P.counted;
    $("#count").closest(".ctl-range").classList.toggle("off", !P.counted);
  }

  const toScreen = (wx, wy) => [(wx - camX) * zoom + W / 2, (wy - camY) * zoom + H / 2];
  const toWorld = (sx, sy) => [(sx - W / 2) / zoom + camX, (sy - H / 2) / zoom + camY];
  const zoomScale = () => Math.max(0.6, Math.min(1.6, Math.sqrt(zoom)));

  // ---- WebGL2 renderer: HDR additive points -> trail decay -> bloom -> tonemap + starfield ----
  function makeGL(gl) {
    const hdr = !!gl.getExtension("EXT_color_buffer_float");
    gl.getExtension("EXT_float_blend");
    const IF = hdr ? gl.RGBA16F : gl.RGBA8, TY = hdr ? gl.HALF_FLOAT : gl.UNSIGNED_BYTE;

    const sh = (type, src) => {
      const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      return s;
    };
    const prog = (vs, fs) => {
      const p = gl.createProgram();
      gl.attachShader(p, sh(gl.VERTEX_SHADER, vs)); gl.attachShader(p, sh(gl.FRAGMENT_SHADER, fs));
      gl.linkProgram(p);
      if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
      const u = {}, nu = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
      for (let i = 0; i < nu; i++) { const nm = gl.getActiveUniform(p, i).name.replace(/\[0\]$/, ""); u[nm] = gl.getUniformLocation(p, nm); }
      return { p, u };
    };
    const FS_VS = `#version 300 es
      out vec2 uv;
      void main(){ vec2 p = vec2(float((gl_VertexID<<1)&2), float(gl_VertexID&2)) * 2.0 - 1.0; uv = p*.5+.5; gl_Position = vec4(p,0,1); }`;

    const fade = prog(FS_VS, `#version 300 es
      precision mediump float; out vec4 o; void main(){ o = vec4(0); }`);

    const pts = prog(`#version 300 es
      in vec2 aPos; in float aSpeed; in float aSize; in float aCol;
      uniform vec2 uCam, uView; uniform float uZoom, uDpr, uZs, uVref;
      uniform vec3 uPal[6];
      out vec3 vColor; flat out float vHeavy;
      vec3 ramp(float t){
        vec3 a = vec3(.16,.32,.95), b = vec3(.52,.72,1.), c = vec3(1.,.96,.88), d = vec3(1.,.66,.28);
        return t < .4 ? mix(a,b,t/.4) : t < .72 ? mix(b,c,(t-.4)/.32) : mix(c,d,(t-.72)/.28);
      }
      void main(){
        vec2 s = (aPos - uCam) * uZoom;
        gl_Position = vec4(s / (uView*.5) * vec2(1,-1), 0, 1);
        vHeavy = step(2.5, aSize);
        vec3 pal = uPal[int(aCol)];
        if (vHeavy > .5) {
          gl_PointSize = aSize * 5.2 * uZs * uDpr;
          vColor = mix(pal, vec3(1.), .3) * 2.2;
        } else {
          gl_PointSize = max(aSize * uZs * 3.6, 2.6) * uDpr;
          float t = clamp(log2(max(aSpeed,1e-3)/uVref) * .5 + .5, 0., 1.);
          vColor = mix(ramp(t), pal, .4) * .95;
        }
      }`, `#version 300 es
      precision mediump float;
      in vec3 vColor; flat in float vHeavy; out vec4 o;
      void main(){
        vec2 q = gl_PointCoord*2.-1.; float d2 = dot(q,q);
        if (d2 > 1.) discard;
        float a = vHeavy > .5 ? exp(-d2*28.)*2.5 + exp(-d2*7.)*.6 + exp(-d2*2.5)*.12 : exp(-d2*5.);
        o = vec4(vColor*a, 1.);
      }`);

    const bright = prog(FS_VS, `#version 300 es
      precision mediump float; in vec2 uv; uniform sampler2D t; out vec4 o;
      void main(){ vec3 c = texture(t, uv).rgb; float l = max(c.r, max(c.g, c.b)); o = vec4(c * smoothstep(.55, 1.4, l), 1.); }`);

    const blur = prog(FS_VS, `#version 300 es
      precision mediump float; in vec2 uv; uniform sampler2D t; uniform vec2 dir; out vec4 o;
      void main(){
        vec3 c = texture(t, uv).rgb * .2270;
        c += (texture(t, uv + dir*1.3846).rgb + texture(t, uv - dir*1.3846).rgb) * .3162;
        c += (texture(t, uv + dir*3.2308).rgb + texture(t, uv - dir*3.2308).rgb) * .0703;
        o = vec4(c, 1.);
      }`);

    const comp = prog(FS_VS, `#version 300 es
      precision highp float; in vec2 uv;
      uniform sampler2D scene, b1, b2; uniform float uBloom, uDpr; uniform vec2 uPar;
      out vec4 o;
      float h(vec2 p){ return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
      float stars(vec2 p, float cell, float dens){
        vec2 c = floor(p / cell), f = p - c*cell;
        float r = h(c); if (r > dens) return 0.;
        vec2 sp = vec2(h(c+3.1), h(c+7.7)) * cell;
        float d = length(f - sp);
        return smoothstep(1.4, 0., d) * (.25 + .75*h(c+1.9));
      }
      void main(){
        vec3 c = texture(scene, uv).rgb;
        c += (texture(b1, uv).rgb * .9 + texture(b2, uv).rgb * 1.3) * uBloom;
        vec2 px = gl_FragCoord.xy / uDpr;
        float s = stars(px + uPar*.04, 46., .32) * .22 + stars(px + uPar*.1, 83., .45) * .38;
        c += vec3(.75,.8,1.) * s;
        c = vec3(1.) - exp(-c * 1.15);
        o = vec4(vec3(.071,.067,.059) + c * (1. - .071), 1.);
      }`);

    const vao = gl.createVertexArray();
    const empty = gl.createVertexArray();
    const buf = gl.createBuffer();
    const data = new Float32Array(MAX * 5);
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, data.byteLength, gl.DYNAMIC_DRAW);
    const attr = (name, size, off) => {
      const loc = gl.getAttribLocation(pts.p, name);
      gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 20, off);
    };
    attr("aPos", 2, 0); attr("aSpeed", 1, 8); attr("aSize", 1, 12); attr("aCol", 1, 16);
    gl.bindVertexArray(null);

    const pal = new Float32Array(PALETTE.flatMap((h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16) / 255)));

    const target = (w, h) => {
      const tex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texImage2D(gl.TEXTURE_2D, 0, IF, w, h, 0, gl.RGBA, TY, null);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      const fb = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
      return { tex, fb, w, h };
    };
    let T = null;
    const free = () => { if (T) for (const k in T) { gl.deleteTexture(T[k].tex); gl.deleteFramebuffer(T[k].fb); } };

    function resize(w, h) {
      free();
      const hw = Math.max(1, w >> 1), hh = Math.max(1, h >> 1), qw = Math.max(1, w >> 2), qh = Math.max(1, h >> 2);
      T = { scene: target(w, h), h1: target(hw, hh), h2: target(hw, hh), q1: target(qw, qh), q2: target(qw, qh) };
      gl.bindFramebuffer(gl.FRAMEBUFFER, T.scene.fb); gl.clearColor(0, 0, 0, 1); gl.clear(gl.COLOR_BUFFER_BIT);
    }

    const pass = (P, dst, tex) => {
      gl.bindFramebuffer(gl.FRAMEBUFFER, dst ? dst.fb : null);
      gl.viewport(0, 0, dst ? dst.w : canvas.width, dst ? dst.h : canvas.height);
      gl.useProgram(P.p);
      if (tex) { gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, tex); gl.uniform1i(P.u.t, 0); }
      gl.bindVertexArray(empty);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    };

    function draw() {
      // 1. trail decay (or clear) on the HDR scene buffer
      gl.bindFramebuffer(gl.FRAMEBUFFER, T.scene.fb);
      gl.viewport(0, 0, T.scene.w, T.scene.h);
      if (needClear || !trails) { gl.clearColor(0, 0, 0, 1); gl.clear(gl.COLOR_BUFFER_BIT); needClear = false; }
      else {
        gl.enable(gl.BLEND); gl.blendFunc(gl.ZERO, gl.CONSTANT_COLOR);
        const k = 0.86; gl.blendColor(k, k, k, 1);
        pass(fade, T.scene);
      }
      // 2. bodies, additive
      for (let i = 0, j = 0; i < n; i++, j += 5) {
        data[j] = x[i]; data[j + 1] = y[i]; data[j + 2] = Math.hypot(vx[i], vy[i]);
        data[j + 3] = size[i]; data[j + 4] = col[i];
      }
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, data, 0, n * 5);
      gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE);
      gl.bindFramebuffer(gl.FRAMEBUFFER, T.scene.fb);
      gl.viewport(0, 0, T.scene.w, T.scene.h);
      gl.useProgram(pts.p);
      gl.uniform2f(pts.u.uCam, camX, camY); gl.uniform2f(pts.u.uView, W, H);
      gl.uniform1f(pts.u.uZoom, zoom); gl.uniform1f(pts.u.uDpr, dpr); gl.uniform1f(pts.u.uZs, zoomScale());
      gl.uniform1f(pts.u.uVref, vRef); gl.uniform3fv(pts.u.uPal, pal);
      gl.bindVertexArray(vao);
      gl.drawArrays(gl.POINTS, 0, n);
      gl.disable(gl.BLEND);
      // 3. bloom: bright pass at half res, blur at half and quarter res
      const bloom = quality === "high";
      if (bloom) {
        pass(bright, T.h1, T.scene.tex);
        gl.useProgram(blur.p);
        const bl = (src, dst, dx, dy) => { gl.useProgram(blur.p); gl.uniform2f(blur.u.dir, dx / src.w, dy / src.h); pass(blur, dst, src.tex); };
        bl(T.h1, T.h2, 1, 0); bl(T.h2, T.h1, 0, 1);
        pass(blur, T.q1, T.h1.tex); // downsample
        bl(T.q1, T.q2, 1, 0); bl(T.q2, T.q1, 0, 1);
        bl(T.q1, T.q2, 2, 0); bl(T.q2, T.q1, 0, 2);
      }
      // 4. composite to screen
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.useProgram(comp.p);
      const bind = (u, unit, tex) => { gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, tex); gl.uniform1i(u, unit); };
      bind(comp.u.scene, 0, T.scene.tex); bind(comp.u.b1, 1, T.h1.tex); bind(comp.u.b2, 2, T.q1.tex);
      gl.uniform1f(comp.u.uBloom, bloom ? 1 : 0); gl.uniform1f(comp.u.uDpr, dpr);
      gl.uniform2f(comp.u.uPar, -camX * zoom, camY * zoom);
      gl.bindVertexArray(empty);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }
    return { resize, draw };
  }

  // ---- 2D canvas fallback (no WebGL2) ----
  const glowCache = {};
  function glow(c) {
    if (glowCache[c]) return glowCache[c];
    const g = document.createElement("canvas"); g.width = g.height = 64;
    const gx = g.getContext("2d"), rg = gx.createRadialGradient(32, 32, 0, 32, 32, 32);
    rg.addColorStop(0, "#fff"); rg.addColorStop(0.18, c); rg.addColorStop(0.45, c + "55"); rg.addColorStop(1, c + "00");
    gx.fillStyle = rg; gx.fillRect(0, 0, 64, 64);
    return (glowCache[c] = g);
  }
  function draw2D() {
    ctx.globalCompositeOperation = "source-over";
    if (needClear || !trails) { ctx.fillStyle = "#12110f"; ctx.fillRect(0, 0, W, H); needClear = false; }
    else { ctx.fillStyle = "rgba(18,17,15,0.16)"; ctx.fillRect(0, 0, W, H); }
    ctx.globalCompositeOperation = "lighter";
    const zs = zoomScale();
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
  }

  // ---- overlay: quadtree + launch arrow ----
  function drawOverlay() {
    octx.clearRect(0, 0, W, H);
    if (showTree) {
      if (mode !== "bh") buildTree();
      octx.strokeStyle = "rgba(143,176,230,0.22)"; octx.lineWidth = 1;
      octx.beginPath();
      for (let i = 0; i < nodes; i++) {
        if (tchild[i] === -1) continue;
        const [sx, sy] = toScreen(tcx[i], tcy[i]), h = th[i] * zoom;
        if (h < 1.5) continue;
        octx.moveTo(sx - h, sy); octx.lineTo(sx + h, sy); octx.moveTo(sx, sy - h); octx.lineTo(sx, sy + h);
      }
      const [rx, ry] = toScreen(tcx[0], tcy[0]), rh = th[0] * zoom;
      octx.rect(rx - rh, ry - rh, 2 * rh, 2 * rh);
      octx.stroke();
    }
    if (drag && drag.moved) {
      octx.strokeStyle = "rgba(238,234,225,.7)"; octx.lineWidth = 1.5; octx.setLineDash([4, 4]);
      octx.beginPath(); octx.moveTo(drag.sx, drag.sy); octx.lineTo(drag.ex, drag.ey); octx.stroke(); octx.setLineDash([]);
      octx.fillStyle = "#eeeae1"; octx.beginPath(); octx.arc(drag.sx, drag.sy, 4, 0, 7); octx.fill();
    }
  }

  function draw() {
    if (R) R.draw(); else draw2D();
    drawOverlay();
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
    if (!e.ctrlKey && !e.metaKey) return; // plain scroll moves the page; Ctrl/⌘ + scroll or trackpad pinch zooms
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
    document.querySelectorAll(".seg-b[data-mode]").forEach((b) => b.classList.toggle("on", b.dataset.mode === md));
    forces(); E0 = energy(); drift = 0;
  };
  document.querySelectorAll(".seg-b[data-mode]").forEach((b) => b.addEventListener("click", () => setMode(b.dataset.mode)));
  const toggle = (id, v) => { const b = $(id); b.classList.toggle("on", v); b.setAttribute("aria-pressed", v); needClear = true; };
  $("#tree").addEventListener("click", () => toggle("#tree", (showTree = !showTree)));
  const setQuality = (q) => {
    quality = q;
    document.querySelectorAll(".q-b").forEach((b) => b.classList.toggle("on", b.dataset.q === q));
    resize(); draw();
  };
  document.querySelectorAll(".q-b").forEach((b) => b.addEventListener("click", () => setQuality(b.dataset.q)));
  $("#trails").addEventListener("click", () => toggle("#trails", (trails = !trails)));
  window.addEventListener("keydown", (e) => {
    if (e.target.closest && e.target.closest("input, button")) { if (e.key !== "q" && e.key !== "t") return; }
    if (e.key === " ") { e.preventDefault(); setRunning(!running); }
    else if (e.key === "q" || e.key === "Q") toggle("#tree", (showTree = !showTree));
    else if (e.key === "t" || e.key === "T") toggle("#trails", (trails = !trails));
  });

  new IntersectionObserver((es) => { visible = es[0].isIntersecting; }).observe(canvas);
  new ResizeObserver(() => { const oz = zoom, ow = Math.min(W, H); resize(); if (ow) zoom = oz * Math.min(W, H) / ow; draw(); }).observe(canvas);

  document.querySelectorAll(".q-b").forEach((b) => b.classList.toggle("on", b.dataset.q === quality));
  if (!R) document.querySelector(".qual").hidden = true;
  resize();
  load(preset);
  setRunning(running);
  draw(); renderStats();
  requestAnimationFrame(frame);
})();
