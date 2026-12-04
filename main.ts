// Nonogram solver: exact line-DP propagation, belief propagation over the
// row/column clue factors with decimation, then probing + DFS. Budgets
// count work, never the clock, so two runs write identical bytes.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const sig = x => 1 / (1 + Math.exp(-x));
const logit = p => { const c = Math.min(1 - 1e-12, Math.max(1e-12, p)); return Math.log(c / (1 - c)); };

// Exact line solve: forward/backward tables over (blocks placed, gap
// position). Returns forced values (0 either, 1 filled, 2 empty) or null.
function solveLine(clue, cells, n) {
  const m = clue.length, W = n + 1;
  const ePre = new Int32Array(W), fPre = new Int32Array(W);
  for (let i = 0; i < n; i++) {
    ePre[i + 1] = ePre[i] + (cells[i] === 2 ? 1 : 0);
    fPre[i + 1] = fPre[i] + (cells[i] === 1 ? 1 : 0);
  }
  const noEmpty = (a, b) => ePre[b] - ePre[a] === 0;
  const pref = new Uint8Array((m + 1) * W);
  pref[0] = 1;
  for (let i = 0; i <= n; i++) for (let k = 0; k <= m; k++) {
    if (!pref[k * W + i]) continue;
    if (i < n && cells[i] !== 1) pref[k * W + i + 1] = 1;
    if (k < m) {
      const c = clue[k];
      if (i + c <= n && noEmpty(i, i + c)) {
        if (i + c === n) pref[(k + 1) * W + n] = 1;
        else if (cells[i + c] !== 1) pref[(k + 1) * W + i + c + 1] = 1;
      }
    }
  }
  if (!pref[m * W + n]) return null;
  const suff = new Uint8Array((m + 1) * W);
  for (let i = 0; i <= n; i++) suff[m * W + i] = fPre[n] - fPre[i] === 0 ? 1 : 0;
  for (let k = m - 1; k >= 0; k--) {
    const c = clue[k];
    for (let i = n; i >= 0; i--) {
      let ok = 0;
      if (i < n && cells[i] !== 1 && suff[k * W + i + 1]) ok = 1;
      else if (i + c <= n && noEmpty(i, i + c)) {
        if (i + c === n) ok = k === m - 1 ? 1 : 0;
        else if (cells[i + c] !== 1 && suff[(k + 1) * W + i + c + 1]) ok = 1;
      }
      suff[k * W + i] = ok;
    }
  }
  const canF = new Uint8Array(n), out = new Int8Array(n);
  for (let k = 0; k < m; k++) {
    const c = clue[k];
    for (let s = 0; s + c <= n; s++) {
      if (!pref[k * W + s] || !noEmpty(s, s + c)) continue;
      const after = s + c === n ? k === m - 1
        : cells[s + c] !== 1 && suff[(k + 1) * W + s + c + 1] === 1;
      if (after) for (let i = s; i < s + c; i++) canF[i] = 1;
    }
  }
  for (let i = 0; i < n; i++) {
    let canE = 0;
    for (let k = 0; k <= m; k++)
      if (pref[k * W + i + 1] && suff[k * W + i + 1]) { canE = 1; break; }
    if (!canE && !canF[i]) return null;
    out[i] = canE && canF[i] ? 0 : canF[i] ? 1 : 2;
  }
  return out;
}

// Clue automaton for BP marginals: states (block k, run r).
function buildLine(clue) {
  const id = new Map(), states = [];
  const add = (k, r) => {
    const key = k * 1024 + r;
    let v = id.get(key);
    if (v === undefined) { v = states.length; id.set(key, v); states.push([k, r]); }
    return v;
  };
  for (let k = 0; k < clue.length; k++) for (let r = 0; r <= clue[k]; r++) add(k, r);
  add(clue.length, 0);
  const s = states.length;
  const tE = new Int32Array(s).fill(-1), tF = new Int32Array(s).fill(-1);
  const accept = new Uint8Array(s);
  states.forEach(([k, r], i) => {
    if (k === clue.length) { tE[i] = i; accept[i] = 1; }
    else if (r === 0) { tE[i] = add(k, 0); tF[i] = add(k, 1); }
    else if (r < clue[k]) tF[i] = add(k, r + 1);
    else { tE[i] = add(k + 1, 0); if (k === clue.length - 1) accept[i] = 1; }
  });
  return { s, tE, tF, accept };
}

class Solver {
  constructor(p, budget) {
    this.p = p; this.budget = budget; this.work = 0;
    this.rl = p.rows.map(buildLine);
    this.cl = p.cols.map(buildLine);
    let filled = 0;
    for (const r of p.rows) for (const c of r) filled += c;
    const d = Math.min(0.85, Math.max(0.15, filled / (p.w * p.h)));
    this.prior = Math.log(d / (1 - d));
    this.bel = new Float64Array(p.w * p.h);
    this.alpha = new Float64Array(128 * 160);
    this.beta = new Float64Array(128 * 160);
  }
  unk(g) { let u = 0; for (let i = 0; i < g.length; i++) if (!g[i]) u++; return u; }

  // Exact line propagation to a fixed point; lines 0..h-1 rows, then cols.
  prop(g, seed) {
    const { w, h, rows, cols } = this.p, total = w + h;
    const inQ = new Uint8Array(total), queue = [];
    const push = l => { if (!inQ[l]) { inQ[l] = 1; queue.push(l); } };
    if (seed) for (const l of seed) push(l);
    else for (let l = 0; l < total; l++) push(l);
    const cells = new Int8Array(Math.max(w, h));
    let head = 0;
    while (head < queue.length) {
      const l = queue[head++]; inQ[l] = 0;
      const isRow = l < h, n = isRow ? w : h;
      const clue = isRow ? rows[l] : cols[l - h];
      for (let i = 0; i < n; i++) cells[i] = isRow ? g[l * w + i] : g[i * w + l - h];
      this.work += n * (clue.length + 2);
      const forced = solveLine(clue, cells, n);
      if (!forced) return false;
      for (let i = 0; i < n; i++) {
        const f = forced[i]; if (!f) continue;
        const idx = isRow ? l * w + i : i * w + l - h;
        if (!g[idx]) { g[idx] = f; push(isRow ? h + i : i); }
        else if (g[idx] !== f) return false;
      }
    }
    return true;
  }

  // Line marginals p(filled) under extrinsic probabilities q.
  marg(line, q, n, out) {
    const { s: S, tE, tF, accept } = line, A = this.alpha, B = this.beta;
    A.fill(0, 0, (n + 1) * S); B.fill(0, 0, (n + 1) * S);
    A[0] = 1;
    for (let i = 0; i < n; i++) {
      const qi = q[i], ei = 1 - qi, base = i * S, next = (i + 1) * S;
      for (let s = 0; s < S; s++) {
        const a = A[base + s]; if (!a) continue;
        if (tE[s] >= 0) A[next + tE[s]] += a * ei;
        if (tF[s] >= 0) A[next + tF[s]] += a * qi;
      }
      let sum = 0;
      for (let s = 0; s < S; s++) sum += A[next + s];
      if (sum > 0) for (let s = 0; s < S; s++) A[next + s] /= sum;
    }
    for (let s = 0; s < S; s++) B[n * S + s] = accept[s];
    for (let i = n - 1; i >= 0; i--) {
      const qi = q[i], ei = 1 - qi, base = i * S, next = (i + 1) * S;
      for (let s = 0; s < S; s++) {
        let v = 0;
        if (tE[s] >= 0) v += ei * B[next + tE[s]];
        if (tF[s] >= 0) v += qi * B[next + tF[s]];
        B[base + s] = v;
      }
      let sum = 0;
      for (let s = 0; s < S; s++) sum += B[base + s];
      if (sum > 0) for (let s = 0; s < S; s++) B[base + s] /= sum;
    }
    for (let i = 0; i < n; i++) {
      let pf = 0, pe = 0;
      const base = i * S, next = (i + 1) * S;
      for (let s = 0; s < S; s++) {
        const a = A[base + s]; if (!a) continue;
        if (tF[s] >= 0) pf += a * q[i] * B[next + tF[s]];
        if (tE[s] >= 0) pe += a * (1 - q[i]) * B[next + tE[s]];
      }
      out[i] = pf + pe > 0 ? pf / (pf + pe) : q[i];
    }
    this.work += n * S * 3;
  }

  // BP sweeps, fixed cells clamped; belief = prior + row + column message.
  bp(g, msgR, msgC, sweeps, damp) {
    const { w, h } = this.p;
    const q = new Float64Array(Math.max(w, h)), mg = new Float64Array(Math.max(w, h));
    for (let sw = 0; sw < sweeps; sw++) {
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
          const i = y * w + x;
          q[x] = g[i] === 1 ? 1 : g[i] === 2 ? 0 : sig(this.prior + msgC[i]);
        }
        this.marg(this.rl[y], q, w, mg);
        for (let x = 0; x < w; x++) {
          const i = y * w + x; if (g[i]) continue;
          const nm = Math.max(-12, Math.min(12, logit(mg[x]) - logit(q[x])));
          msgR[i] += damp * (nm - msgR[i]);
        }
      }
      for (let x = 0; x < w; x++) {
        for (let y = 0; y < h; y++) {
          const i = y * w + x;
          q[y] = g[i] === 1 ? 1 : g[i] === 2 ? 0 : sig(this.prior + msgR[i]);
        }
        this.marg(this.cl[x], q, h, mg);
        for (let y = 0; y < h; y++) {
          const i = y * w + x; if (g[i]) continue;
          const nm = Math.max(-12, Math.min(12, logit(mg[y]) - logit(q[y])));
          msgC[i] += damp * (nm - msgC[i]);
        }
      }
    }
    for (let i = 0; i < g.length; i++)
      this.bel[i] = g[i] === 1 ? 30 : g[i] === 2 ? -30 : this.prior + msgR[i] + msgC[i];
  }

  // Probing: try cells both ways with propagation only; a contradicting
  // value forces the other, cells forced under both are forced. Returns
  // best branch cell by lookahead gain, -1 solved, -2 unsat.
  probe(g, limit) {
    const { w, h } = this.p, order = [];
    for (let i = 0; i < g.length; i++) if (!g[i]) order.push(i);
    order.sort((a, b) => Math.abs(this.bel[b]) - Math.abs(this.bel[a]) || a - b);
    let best = -1, bestGain = -1, scanned = 0;
    for (const idx of order) {
      if (scanned >= limit || this.work > this.budget) break;
      if (g[idx]) continue;
      scanned++;
      const y = (idx / w) | 0, x = idx % w, res = [];
      for (const v of [1, 2]) {
        const copy = Int8Array.from(g); copy[idx] = v;
        res.push(this.prop(copy, [y, h + x]) ? copy : null);
      }
      const a = res[0], b = res[1];
      if (!a && !b) return -2;
      if (!a || !b) { g.set(a ?? b); return this.probe(g, limit); }
      let gain = 0, deduced = false;
      for (let i = 0; i < g.length; i++) {
        if (!g[i] && a[i] && a[i] === b[i]) { g[i] = a[i]; deduced = true; }
        if (a[i]) gain++;
        if (b[i]) gain++;
      }
      if (deduced) {
        if (!this.prop(g, null)) return -2;
        return this.probe(g, limit);
      }
      if (gain > bestGain) { bestGain = gain; best = idx; }
    }
    return best;
  }

  search(g, depth) {
    if (this.work > this.budget) return null;
    if (!this.unk(g)) return g;
    let cell = -1;
    if (depth <= 8) {
      cell = this.probe(g, depth === 0 ? 100000 : 160);
      if (cell === -2) return null;
      if (!this.unk(g)) return g;
    }
    if (cell < 0) {
      let bestAbs = -1;
      for (let i = 0; i < g.length; i++)
        if (!g[i] && Math.abs(this.bel[i]) > bestAbs) { bestAbs = Math.abs(this.bel[i]); cell = i; }
    }
    if (cell < 0) return g;
    const y = (cell / this.p.w) | 0, x = cell % this.p.w;
    const first = this.bel[cell] >= 0 ? 1 : 2;
    for (const v of [first, first === 1 ? 2 : 1]) {
      const copy = Int8Array.from(g); copy[cell] = v;
      if (this.prop(copy, [y, this.p.h + x])) {
        const solved = this.search(copy, depth + 1);
        if (solved) return solved;
      }
      if (this.work > this.budget) return null;
    }
    return null;
  }

  // One decimation attempt; retries perturb the initial messages and vary
  // damping/threshold so they explore different BP fixed points.
  attempt(t) {
    const { w, h } = this.p;
    const damp = [0.55, 0.4, 0.7, 0.5, 0.62, 0.45, 0.75, 0.35][t % 8];
    const thrShift = [0, 0.7, -0.5, 1.2, 0.3, -1, 0.9, 1.6][t % 8];
    const g = new Int8Array(w * h);
    if (!this.prop(g, null)) return null;
    const msgR = new Float64Array(w * h), msgC = new Float64Array(w * h);
    if (t) {
      let s = t * 2654435761 >>> 0;
      for (let i = 0; i < w * h; i++) {
        s = (s * 1103515245 + 12345) & 0x7fffffff;
        msgR[i] = (s / 0x7fffffff - 0.5) * (0.8 + t * 0.35);
        s = (s * 1103515245 + 12345) & 0x7fffffff;
        msgC[i] = (s / 0x7fffffff - 0.5) * (0.8 + t * 0.35);
      }
    }
    for (let round = 0; round < 140; round++) {
      const u = this.unk(g);
      if (!u) return g;
      if (this.work > this.budget) return null;
      if (u <= 320) {
        this.bp(g, msgR, msgC, 3, damp);
        const solved = this.search(Int8Array.from(g), 0);
        if (solved) return solved;
        return null;
      }
      this.bp(g, msgR, msgC, round === 0 ? 16 : 5, damp);
      const order = [];
      for (let i = 0; i < g.length; i++) if (!g[i]) order.push(i);
      order.sort((a, b) => Math.abs(this.bel[b]) - Math.abs(this.bel[a]) || a - b);
      // Fix only cells BP is very sure about; one wrong fixing can poison
      // the attempt. Lower the bar only if too few qualify.
      const cap = Math.max(10, Math.min(320, Math.round(u / 10)));
      let batch = 0;
      for (const base of [7, 6, 5, 4.5, 4, 3.5, 3]) {
        batch = 0;
        while (batch < order.length && Math.abs(this.bel[order[batch]]) >= base + thrShift) batch++;
        if (batch >= Math.max(10, u / 60) || base === 3) break;
      }
      batch = Math.max(1, Math.min(cap, batch));
      for (;;) {
        const copy = Int8Array.from(g);
        for (let j = 0; j < batch; j++) {
          const idx = order[j];
          copy[idx] = this.bel[idx] >= 0 ? 1 : 2;
        }
        if (this.prop(copy, null)) { g.set(copy); break; }
        if (batch === 1) {
          const idx = order[0];
          g[idx] = this.bel[idx] >= 0 ? 2 : 1;
          if (!this.prop(g, null)) return null;
          break;
        }
        batch = Math.max(1, (batch / 2) | 0);
      }
    }
    return this.unk(g) ? null : g;
  }

  solve() {
    for (let t = 0; t < 12; t++) {
      const solved = this.attempt(t);
      if (solved) return solved;
      if (this.work > this.budget) break;
    }
    const fb = new Int8Array(this.p.w * this.p.h);
    this.prop(fb, null);
    for (let i = 0; i < fb.length; i++) if (!fb[i] && this.bel[i] > 0) fb[i] = 1;
    return fb;
  }
}

function parse(text) {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0].trim().split(/\s+/).map(Number);
  const clue = l => l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number);
  return { w, h, rows: lines.slice(1, 1 + h).map(clue), cols: lines.slice(1 + h, 1 + h + w).map(clue) };
}

const ids = readdirSync(I).sort();
const puzzles = ids.map(id => parse(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')));
// One deterministic work pool for the set, allocated by area with a reserve
// for later instances, keeping the run well under the 60 s wall.
let pool = 2200000000;
for (let t = 0; t < ids.length; t++) {
  const p = puzzles[t], area = p.w * p.h;
  let reserve = 0;
  for (let j = t + 1; j < ids.length; j++) reserve += 35000 * puzzles[j].w * puzzles[j].h;
  const budget = Math.min(150000 * area, Math.max(35000 * area, pool - reserve));
  const solver = new Solver(p, budget);
  const g = solver.solve();
  pool -= solver.work;
  const lines = [];
  for (let y = 0; y < p.h; y++) {
    let line = '';
    for (let x = 0; x < p.w; x++) line += g[y * p.w + x] === 1 ? '#' : '.';
    lines.push(line);
  }
  mkdirSync(join(O, ids[t]), { recursive: true });
  writeFileSync(join(O, ids[t], 'solution.txt'), lines.join('\n') + '\n');
}
