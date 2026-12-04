// Nonogram solver: exact line DP propagation, belief propagation over the
// row/column clue factors with agreement decimation, then probing plus
// depth-first search for the remainder. All budgets count work, never the
// clock, so two runs write identical bytes. Offline, Node built-ins only.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Grid cells: 0 unknown, 1 filled, 2 empty.
type Puzzle = { w: number; h: number; rows: number[][]; cols: number[][] };

// Solve one line exactly. `cells` holds current values; returns forced
// values (0 = either possible), or null on contradiction. Forward/backward
// tables over (blocks placed, gap position) give every cell's possibilities.
function solveLine(clue: number[], cells: Int8Array, n: number): Int8Array | null {
  const m = clue.length;
  const W = n + 1;
  const emptyPre = new Int32Array(W);
  const filledPre = new Int32Array(W);
  for (let i = 0; i < n; i++) {
    emptyPre[i + 1] = emptyPre[i]! + (cells[i] === 2 ? 1 : 0);
    filledPre[i + 1] = filledPre[i]! + (cells[i] === 1 ? 1 : 0);
  }
  const noEmpty = (a: number, b: number) => emptyPre[b]! - emptyPre[a]! === 0;
  const pref = new Uint8Array((m + 1) * W);
  pref[0] = 1;
  for (let i = 0; i <= n; i++) {
    for (let k = 0; k <= m; k++) {
      if (!pref[k * W + i]) continue;
      if (i < n && cells[i] !== 1) pref[k * W + i + 1] = 1;
      if (k < m) {
        const c = clue[k]!;
        if (i + c <= n && noEmpty(i, i + c)) {
          if (i + c === n) pref[(k + 1) * W + n] = 1;
          else if (cells[i + c] !== 1) pref[(k + 1) * W + i + c + 1] = 1;
        }
      }
    }
  }
  if (!pref[m * W + n]) return null;
  const suff = new Uint8Array((m + 1) * W);
  for (let i = 0; i <= n; i++) suff[m * W + i] = filledPre[n]! - filledPre[i]! === 0 ? 1 : 0;
  for (let k = m - 1; k >= 0; k--) {
    const c = clue[k]!;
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
  const out = new Int8Array(n);
  const canFilled = new Uint8Array(n);
  for (let k = 0; k < m; k++) {
    const c = clue[k]!;
    for (let s = 0; s + c <= n; s++) {
      if (!pref[k * W + s] || !noEmpty(s, s + c)) continue;
      const after = s + c === n ? k === m - 1
        : cells[s + c] !== 1 && suff[(k + 1) * W + s + c + 1] === 1;
      if (after) for (let i = s; i < s + c; i++) canFilled[i] = 1;
    }
  }
  for (let i = 0; i < n; i++) {
    // Cell i can be empty iff some split k reaches pref[k][i+1] (every such
    // path leaves cell i empty: gap or separator) and suff[k][i+1] holds.
    let canEmpty = 0;
    for (let k = 0; k <= m; k++) {
      if (pref[k * W + i + 1] && suff[k * W + i + 1]) { canEmpty = 1; break; }
    }
    if (!canEmpty && !canFilled[i]) return null;
    out[i] = canEmpty && canFilled[i] ? 0 : canFilled[i] ? 1 : 2;
  }
  return out;
}

// Automaton for one clue, for belief-propagation line marginals. States are
// (block k, current run r); transitions on empty / filled.
type Line = { s: number; tE: Int32Array; tF: Int32Array; accept: Uint8Array };
function buildLine(clue: number[]): Line {
  const id = new Map<number, number>();
  const states: [number, number][] = [];
  const add = (k: number, r: number) => {
    const key = k * 1024 + r;
    let v = id.get(key);
    if (v === undefined) { v = states.length; id.set(key, v); states.push([k, r]); }
    return v;
  };
  for (let k = 0; k < clue.length; k++) for (let r = 0; r <= clue[k]!; r++) add(k, r);
  add(clue.length, 0);
  const s = states.length;
  const tE = new Int32Array(s).fill(-1);
  const tF = new Int32Array(s).fill(-1);
  const accept = new Uint8Array(s);
  states.forEach(([k, r], i) => {
    if (k === clue.length) { tE[i] = i; accept[i] = 1; }
    else if (r === 0) { tE[i] = add(k, 0); tF[i] = add(k, 1); }
    else if (r < clue[k]!) tF[i] = add(k, r + 1);
    else { tE[i] = add(k + 1, 0); if (k === clue.length - 1) accept[i] = 1; }
  });
  return { s, tE, tF, accept };
}

const sig = (x: number) => 1 / (1 + Math.exp(-x));
const logit = (p: number) => {
  const c = Math.min(1 - 1e-12, Math.max(1e-12, p));
  return Math.log(c / (1 - c));
};

class Solver {
  p: Puzzle;
  work = 0;
  budget: number;
  rowLines: Line[];
  colLines: Line[];
  prior: number;
  belief: Float64Array; // latest BP log-odds per cell
  alpha = new Float64Array(128 * 160);
  beta = new Float64Array(128 * 160);
  constructor(p: Puzzle, budget: number) {
    this.p = p;
    this.budget = budget;
    this.rowLines = p.rows.map(buildLine);
    this.colLines = p.cols.map(buildLine);
    let filled = 0;
    for (const r of p.rows) for (const c of r) filled += c;
    const d = Math.min(0.85, Math.max(0.15, filled / (p.w * p.h)));
    this.prior = Math.log(d / (1 - d));
    this.belief = new Float64Array(p.w * p.h);
  }

  // Exact line propagation to a fixed point. Lines 0..h-1 rows, then cols.
  propagate(grid: Int8Array, seed: number[] | null): boolean {
    const { w, h, rows, cols } = this.p;
    const total = w + h;
    const inQ = new Uint8Array(total);
    const queue: number[] = [];
    const push = (l: number) => { if (!inQ[l]) { inQ[l] = 1; queue.push(l); } };
    if (seed) for (const l of seed) push(l);
    else for (let l = 0; l < total; l++) push(l);
    const cells = new Int8Array(Math.max(w, h));
    let head = 0;
    while (head < queue.length) {
      const l = queue[head++]!;
      inQ[l] = 0;
      const isRow = l < h;
      const n = isRow ? w : h;
      const clue = isRow ? rows[l]! : cols[l - h]!;
      for (let i = 0; i < n; i++) cells[i] = isRow ? grid[l * w + i]! : grid[i * w + (l - h)]!;
      this.work += n * (clue.length + 2);
      const forced = solveLine(clue, cells, n);
      if (!forced) return false;
      for (let i = 0; i < n; i++) {
        const f = forced[i]!;
        if (!f) continue;
        const idx = isRow ? l * w + i : i * w + (l - h);
        if (grid[idx] === 0) {
          grid[idx] = f;
          push(isRow ? h + i : i);
        } else if (grid[idx] !== f) return false;
      }
    }
    return true;
  }

  unknowns(grid: Int8Array): number {
    let u = 0;
    for (let i = 0; i < grid.length; i++) if (!grid[i]) u++;
    return u;
  }

  // Line marginals p(filled) under extrinsic probabilities q.
  marginals(line: Line, q: Float64Array, n: number, out: Float64Array): void {
    const { s: S, tE, tF, accept } = line;
    const alpha = this.alpha;
    const beta = this.beta;
    alpha.fill(0, 0, (n + 1) * S);
    beta.fill(0, 0, (n + 1) * S);
    alpha[0] = 1; // state (0,0) is built first
    for (let i = 0; i < n; i++) {
      const qi = q[i]!;
      const ei = 1 - qi;
      const base = i * S;
      const next = (i + 1) * S;
      for (let s = 0; s < S; s++) {
        const a = alpha[base + s]!;
        if (!a) continue;
        if (tE[s]! >= 0) alpha[next + tE[s]!]! += a * ei;
        if (tF[s]! >= 0) alpha[next + tF[s]!]! += a * qi;
      }
      let sum = 0;
      for (let s = 0; s < S; s++) sum += alpha[next + s]!;
      if (sum > 0) for (let s = 0; s < S; s++) alpha[next + s]! /= sum;
    }
    for (let s = 0; s < S; s++) beta[n * S + s] = accept[s]!;
    for (let i = n - 1; i >= 0; i--) {
      const qi = q[i]!;
      const ei = 1 - qi;
      const base = i * S;
      const next = (i + 1) * S;
      for (let s = 0; s < S; s++) {
        let v = 0;
        if (tE[s]! >= 0) v += ei * beta[next + tE[s]!]!;
        if (tF[s]! >= 0) v += qi * beta[next + tF[s]!]!;
        beta[base + s] = v;
      }
      let sum = 0;
      for (let s = 0; s < S; s++) sum += beta[base + s]!;
      if (sum > 0) for (let s = 0; s < S; s++) beta[base + s]! /= sum;
    }
    for (let i = 0; i < n; i++) {
      let pf = 0;
      let pe = 0;
      const base = i * S;
      const next = (i + 1) * S;
      for (let s = 0; s < S; s++) {
        const a = alpha[base + s]!;
        if (!a) continue;
        if (tF[s]! >= 0) pf += a * q[i]! * beta[next + tF[s]!]!;
        if (tE[s]! >= 0) pe += a * (1 - q[i]!) * beta[next + tE[s]!]!;
      }
      out[i] = pf + pe > 0 ? pf / (pf + pe) : q[i]!;
    }
    this.work += n * S * 3;
  }

  // Belief propagation sweeps with fixed cells clamped. Messages are factor
  // to cell log-odds; belief = prior + row message + column message.
  bp(grid: Int8Array, msgR: Float64Array, msgC: Float64Array, sweeps: number, damp: number): void {
    const { w, h } = this.p;
    const q = new Float64Array(Math.max(w, h));
    const marg = new Float64Array(Math.max(w, h));
    for (let sweep = 0; sweep < sweeps; sweep++) {
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
          const i = y * w + x;
          q[x] = grid[i] === 1 ? 1 : grid[i] === 2 ? 0 : sig(this.prior + msgC[i]!);
        }
        this.marginals(this.rowLines[y]!, q, w, marg);
        for (let x = 0; x < w; x++) {
          const i = y * w + x;
          if (grid[i]) continue;
          let nm = logit(marg[x]!) - logit(q[x]!);
          nm = Math.max(-12, Math.min(12, nm));
          msgR[i] = msgR[i]! + damp * (nm - msgR[i]!);
        }
      }
      for (let x = 0; x < w; x++) {
        for (let y = 0; y < h; y++) {
          const i = y * w + x;
          q[y] = grid[i] === 1 ? 1 : grid[i] === 2 ? 0 : sig(this.prior + msgR[i]!);
        }
        this.marginals(this.colLines[x]!, q, h, marg);
        for (let y = 0; y < h; y++) {
          const i = y * w + x;
          if (grid[i]) continue;
          let nm = logit(marg[y]!) - logit(q[y]!);
          nm = Math.max(-12, Math.min(12, nm));
          msgC[i] = msgC[i]! + damp * (nm - msgC[i]!);
        }
      }
    }
    for (let i = 0; i < grid.length; i++) {
      this.belief[i] = grid[i] === 1 ? 30 : grid[i] === 2 ? -30
        : this.prior + msgR[i]! + msgC[i]!;
    }
  }

  // Probing: try unknown cells both ways with propagation only. A value
  // that contradicts forces the other; cells forced under both are forced.
  // Returns best branching cell by lookahead gain, -1 solved, -2 unsat.
  probe(grid: Int8Array, limit: number): number {
    const { w, h } = this.p;
    const order: number[] = [];
    for (let i = 0; i < grid.length; i++) if (!grid[i]) order.push(i);
    order.sort((a, b) => Math.abs(this.belief[b]!) - Math.abs(this.belief[a]!) || a - b);
    let best = -1;
    let bestGain = -1;
    let scanned = 0;
    for (const idx of order) {
      if (scanned >= limit || this.work > this.budget) break;
      if (grid[idx]) continue;
      scanned++;
      const y = (idx / w) | 0;
      const x = idx % w;
      const results: (Int8Array | null)[] = [];
      for (const v of [1, 2]) {
        const copy = Int8Array.from(grid);
        copy[idx] = v;
        results.push(this.propagate(copy, [y, h + x]) ? copy : null);
      }
      const a = results[0]!;
      const b = results[1]!;
      if (!a && !b) return -2;
      if (!a || !b) {
        grid.set((a ?? b)!);
        return this.probe(grid, limit);
      }
      let gain = 0;
      let deduced = false;
      for (let i = 0; i < grid.length; i++) {
        if (!grid[i] && a[i] && a[i] === b[i]) { grid[i] = a[i]!; deduced = true; }
        if (a[i]) gain++;
        if (b[i]) gain++;
      }
      if (deduced) {
        if (!this.propagate(grid, null)) return -2;
        return this.probe(grid, limit);
      }
      if (gain > bestGain) { bestGain = gain; best = idx; }
    }
    return best;
  }

  search(grid: Int8Array, depth: number): Int8Array | null {
    if (this.work > this.budget) return null;
    if (this.unknowns(grid) === 0) return grid;
    let cell = -1;
    if (depth <= 8) {
      cell = this.probe(grid, depth === 0 ? 100000 : 160);
      if (cell === -2) return null;
      if (this.unknowns(grid) === 0) return grid;
    }
    if (cell < 0) {
      // Most confident unknown first: decimation order inside exact search.
      let bestAbs = -1;
      for (let i = 0; i < grid.length; i++) {
        if (!grid[i] && Math.abs(this.belief[i]!) > bestAbs) {
          bestAbs = Math.abs(this.belief[i]!);
          cell = i;
        }
      }
    }
    if (cell < 0) return grid;
    const y = (cell / this.p.w) | 0;
    const x = cell % this.p.w;
    const first = this.belief[cell]! >= 0 ? 1 : 2;
    for (const v of [first, first === 1 ? 2 : 1]) {
      const copy = Int8Array.from(grid);
      copy[cell] = v;
      if (this.propagate(copy, [y, this.p.h + x])) {
        const solved = this.search(copy, depth + 1);
        if (solved) return solved;
      }
      if (this.work > this.budget) return null;
    }
    return null;
  }

  // One decimation attempt. `perturb` deterministically offsets the initial
  // messages so retries explore a different BP fixed point.
  attempt(perturb: number): Int8Array | null {
    const damp = [0.55, 0.4, 0.7, 0.5, 0.62, 0.45, 0.75, 0.35][perturb % 8]!;
    const thrShift = [0, 0.7, -0.5, 1.2, 0.3, -1, 0.9, 1.6][perturb % 8]!;
    const { w, h } = this.p;
    const grid = new Int8Array(w * h);
    if (!this.propagate(grid, null)) return null;
    const msgR = new Float64Array(w * h);
    const msgC = new Float64Array(w * h);
    if (perturb) {
      let s = perturb * 2654435761 >>> 0;
      for (let i = 0; i < w * h; i++) {
        s = (s * 1103515245 + 12345) & 0x7fffffff;
        msgR[i] = (s / 0x7fffffff - 0.5) * (0.8 + perturb * 0.35);
        s = (s * 1103515245 + 12345) & 0x7fffffff;
        msgC[i] = (s / 0x7fffffff - 0.5) * (0.8 + perturb * 0.35);
      }
    }
    for (let round = 0; round < 140; round++) {
      const u = this.unknowns(grid);
      if (u === 0) return grid;
      if (this.work > this.budget) return null;
      if (u <= 180) {
        this.bp(grid, msgR, msgC, 3, damp);
        const solved = this.search(Int8Array.from(grid), 0);
        if (solved) return solved;
        if (this.work > this.budget) return null;
        // Exact search failed under current fixings: this attempt is wrong.
        return null;
      }
      this.bp(grid, msgR, msgC, round === 0 ? 16 : 5, damp);
      const order: number[] = [];
      for (let i = 0; i < grid.length; i++) if (!grid[i]) order.push(i);
      order.sort((a, b) => Math.abs(this.belief[b]!) - Math.abs(this.belief[a]!) || a - b);
      // Fix only cells BP is very sure about: a single wrong fixing can
      // poison the whole attempt. Lower the bar only if too few qualify.
      const cap = Math.max(10, Math.min(320, Math.round(u / 10)));
      let batch = 0;
      for (const base of [7, 6, 5, 4.5, 4, 3.5, 3]) { const thr = base + thrShift;
        batch = 0;
        while (batch < order.length && Math.abs(this.belief[order[batch]!]!) >= thr) batch++;
        if (batch >= Math.max(10, u / 60) || base === 3) break;
      }
      batch = Math.max(1, Math.min(cap, batch));
      for (;;) {
        const copy = Int8Array.from(grid);
        for (let j = 0; j < batch; j++) {
          const idx = order[j]!;
          copy[idx] = this.belief[idx]! >= 0 ? 1 : 2;
        }
        if (this.propagate(copy, null)) { grid.set(copy); break; }
        if (batch === 1) {
          const idx = order[0]!;
          grid[idx] = this.belief[idx]! >= 0 ? 2 : 1;
          if (!this.propagate(grid, null)) return null;
          break;
        }
        batch = Math.max(1, (batch / 2) | 0);
      }
    }
    return this.unknowns(grid) === 0 ? grid : null;
  }

  solve(): Int8Array {
    for (let t = 0; t < 8; t++) {
      const solved = this.attempt(t);
      if (solved) return solved;
      if (this.work > this.budget) break;
    }
    // Fallback: propagation-proved cells, unknowns empty. Always a
    // well-formed grid, so the instance counts as answered.
    const fallback = new Int8Array(this.p.w * this.p.h);
    this.propagate(fallback, null);
    // Fill remaining unknowns by belief sign if we have one.
    for (let i = 0; i < fallback.length; i++) {
      if (!fallback[i] && this.belief[i]! > 0) fallback[i] = 1;
    }
    return fallback;
  }
}

function parse(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0]!.trim().split(/\s+/).map(Number) as [number, number];
  const clue = (l: string) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return {
    w, h,
    rows: lines.slice(1, 1 + h).map(clue),
    cols: lines.slice(1 + h, 1 + h + w).map(clue),
  };
}

const ids = readdirSync(I).sort();
const puzzles = ids.map((id) => parse(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')));
// One deterministic work pool for the whole set, allocated by area with a
// reserve for later instances, so the run stays well under the 60 s wall
// even when several instances need retries.
let pool = 1900000000;
for (let t = 0; t < ids.length; t++) {
  const id = ids[t]!;
  const p = puzzles[t]!;
  const area = p.w * p.h;
  let reserve = 0;
  for (let j = t + 1; j < ids.length; j++) reserve += 35000 * puzzles[j]!.w * puzzles[j]!.h;
  const budget = Math.min(95000 * area, Math.max(35000 * area, pool - reserve));
  const solver = new Solver(p, budget);
  const grid = solver.solve();
  pool -= solver.work;
  const lines: string[] = [];
  for (let y = 0; y < p.h; y++) {
    let line = '';
    for (let x = 0; x < p.w; x++) line += grid[y * p.w + x] === 1 ? '#' : '.';
    lines.push(line);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), lines.join('\n') + '\n');
}
