// Nonogram solver entry for make.fun's nonogram-solver-01.
//
// Reads every instance under MAKEFUN_INPUT_DIR (default /input): <id>/puzzle.txt holds
// "<width> <height>", then the row clues (top to bottom), then the column clues (left to
// right), block lengths separated by spaces, an empty line's clue written "0". Writes
// <id>/solution.txt under MAKEFUN_OUTPUT_DIR (default /output): one line per row of '#'
// (filled) and '.' (empty), a newline after each line.
//
// Method, per puzzle, inside a wall slice proportional to its area:
//   1. Row-sequential search: rows are generated top to bottom under their clue
//      automata while every column carries an automaton state plus a table of
//      whether that state can still complete its clue in the rows remaining.
//      Tried on the puzzle and on its vertical flip (a different tree).
//   2. Probing depth-first search: exact per-line placement DP (forward/backward
//      automaton over the clue blocks) drives row/column propagation; probing
//      tries every unknown cell both ways and adopts what survives; whatever
//      stays unknown is settled by depth-first search with probing at every
//      node, branching on a cell of the most constrained line.
//   Big puzzles (area >= 3000) take a different pipeline: a quick
//   row-sequential dive, then line-snap local search (seeded chains minimizing
//   the sum of exact per-line DP distances), then the probing search with
//   whatever counted budget remains. On the practice set the 60–70 tier still
//   does not finish — the snap search descends to ~150–200 total DP distance
//   but never to 0 — so those instances keep the no-points fallback.
// All work limits are counted (generation steps, line solves), never the clock;
// the wall clock is read only as a brake so the run stays inside the 60 s set
// budget on a slow machine. An instance the searches cannot finish (on the
// practice set: none of the six smaller ones) is answered with the partial
// grid, unknowns written empty — a valid-format answer worth no points,
// exactly like the house baseline's fallback.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Exact line solving.
//
// solveLineInto(line, clue, out): line/out are Int8Array of length L with cells
// UNKNOWN/FILLED/EMPTY. Returns false when no placement of the clue's blocks is
// consistent with `line` (a contradiction). Otherwise writes into `out` the cells
// every consistent placement agrees on (cells placements disagree on stay UNKNOWN).
// ---------------------------------------------------------------------------

// Scratch buffers; solveLineInto never re-enters. The DP tables are sized by
// (blocks x line length) and the prefix/mark arrays by line length alone; the two
// capacities are tracked separately, since a long line with few blocks needs
// bigger prefix arrays than a short line with many blocks that sized the tables.
let dpCap = 0;
let lenCap = 0;
let fwd = new Uint8Array(0);
let bwd = new Uint8Array(0);
let emptyBefore = new Int32Array(0);
let filledBefore = new Int32Array(0);
let canEmpty = new Uint8Array(0);
let fillMark = new Int32Array(0);

function ensureScratch(L, k) {
  const needDp = (k + 1) * (L + 2);
  if (needDp > dpCap) {
    dpCap = needDp * 2;
    fwd = new Uint8Array(dpCap);
    bwd = new Uint8Array(dpCap);
  }
  if (L + 2 > lenCap) {
    lenCap = (L + 2) * 2;
    emptyBefore = new Int32Array(lenCap);
    filledBefore = new Int32Array(lenCap);
    canEmpty = new Uint8Array(lenCap);
    fillMark = new Int32Array(lenCap);
  }
}

function solveLineInto(line, clue, out) {
  const L = line.length;
  const k = clue.length;
  ensureScratch(L, k);
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;
  // fwd[j * W1 + i]: blocks 0..j-1 fit in [0, i), with cell i-1 (if any) not filled by block j-1's run.
  const W1 = L + 1;
  const W2 = L + 2;
  // Sentinel cells the recurrences read but never write (a fresh table would hold 0
  // there: no blocks fit in an empty prefix/suffix). The scratch is reused, so clear
  // them explicitly: fwd[j][0] for j >= 1, bwd[j][L] and bwd[j][L + 1] for j < k.
  for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
  for (let j = 0; j < k; j++) {
    bwd[j * W2 + L] = 0;
    bwd[j * W2 + L + 1] = 0;
  }
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        ok = j === 1 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  // bwd[j * W2 + i]: blocks j..k-1 fit in [i, L), with cell i (if any) not filled by block j's run start... 
  // (mirror image of fwd: bwd[j][i] means blocks j..k-1 fit in [i, L) and cell i-1 is not inside a block).
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        ok = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }
  // Cell c can be empty iff some split j has blocks 0..j-1 in [0, c) and blocks j..k-1 in [c+1, L).
  for (let c = 0; c < L; c++) {
    canEmpty[c] = 0;
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  // Cell c can be filled iff some block placement covers it; mark coverage with a difference array.
  fillMark.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    const fbase = j * W1;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[fbase + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Propagation: run the line DP over dirty rows/columns until a fixed point.
// ---------------------------------------------------------------------------

class Budget {
  constructor(limit) {
    this.left = limit;
    this.used = 0;
  }
  spend(n) {
    this.used += n;
    this.left -= n;
    return this.left >= 0;
  }
}

// Returns 'solved' | 'stuck' | 'contradiction' | 'out' (budget spent).
// grid is updated in place. dirtyRows/dirtyCols are Uint8Array flags consumed by the call.
function propagate(p, grid, dirtyRows, dirtyCols, budget) {
  const { W, H, rowClues, colClues } = p;
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  for (;;) {
    let anyDirty = false;
    for (let y = 0; y < H; y++) {
      if (!dirtyRows[y]) continue;
      dirtyRows[y] = 0;
      anyDirty = true;
      let unknown = 0;
      const base = y * W;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[base + x];
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (!budget.spend(1)) return 'out';
      if (!solveLineInto(rowBuf, rowClues[y], rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[base + x] = rowOut[x];
          dirtyCols[x] = 1;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!dirtyCols[x]) continue;
      dirtyCols[x] = 0;
      anyDirty = true;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (!budget.spend(1)) return 'out';
      if (!solveLineInto(colBuf, colClues[x], colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          dirtyRows[y] = 1;
        }
      }
    }
    if (!anyDirty) break;
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verify(p, grid) ? 'solved' : 'contradiction';
}

function lineClueOf(cells, n, get) {
  const out = [];
  let run = 0;
  for (let i = 0; i < n; i++) {
    if (get(i) === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function sameClue(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

/** Whether a complete grid satisfies every clue. */
function verify(p, grid) {
  const { W, H, rowClues, colClues } = p;
  for (let y = 0; y < H; y++) {
    if (!sameClue(lineClueOf(grid, W, (i) => grid[y * W + i]), rowClues[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    if (!sameClue(lineClueOf(grid, H, (i) => grid[i * W + x]), colClues[x])) return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Probing: propagation, then every unknown cell tried both ways on a copy.
// A value whose trial contradicts is ruled out (the other trial's grid, fully
// propagated, is adopted); cells both trials settle the same way are set by
// consensus. Repeats until a full pass moves nothing. This is what turns the
// generator's "line solving stalls" puzzles into shallow searches.
// ---------------------------------------------------------------------------

// Returns 'solved' | 'stuck' | 'contradiction' | 'out'; grid updated in place.
function probe(p, grid, budget, deadline) {
  const { W, H } = p;
  const dr0 = new Uint8Array(H).fill(1);
  const dc0 = new Uint8Array(W).fill(1);
  let status = propagate(p, grid, dr0, dc0, budget);
  if (status !== 'stuck') return status;
  for (;;) {
    let moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (budget.left <= 0 || Date.now() > deadline) return 'out';
      const cy = (cell / W) | 0;
      const cx = cell % W;
      const a = grid.slice();
      a[cell] = FILLED;
      const adr = new Uint8Array(H);
      const adc = new Uint8Array(W);
      adr[cy] = 1;
      adc[cx] = 1;
      const sa = propagate(p, a, adr, adc, budget);
      if (sa === 'out') return 'out';
      if (sa === 'solved') {
        grid.set(a);
        return 'solved';
      }
      const b = grid.slice();
      b[cell] = EMPTY;
      const bdr = new Uint8Array(H);
      const bdc = new Uint8Array(W);
      bdr[cy] = 1;
      bdc[cx] = 1;
      const sb = propagate(p, b, bdr, bdc, budget);
      if (sb === 'out') return 'out';
      if (sb === 'solved' && sa === 'contradiction') {
        grid.set(b);
        return 'solved';
      }
      if (sa === 'contradiction' && sb === 'contradiction') return 'contradiction';
      let changed = false;
      if (sa === 'contradiction') {
        grid.set(b);
        changed = true;
      } else if (sb === 'contradiction') {
        grid.set(a);
        changed = true;
      } else {
        const cr = new Uint8Array(H);
        const cc = new Uint8Array(W);
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a[i] !== UNKNOWN && a[i] === b[i]) {
            grid[i] = a[i];
            cr[(i / W) | 0] = 1;
            cc[i % W] = 1;
            changed = true;
          }
        }
        if (changed) {
          const s2 = propagate(p, grid, cr, cc, budget);
          if (s2 !== 'stuck') return s2;
        }
      }
      if (changed) moved = true;
    }
    if (!moved) return 'stuck';
  }
}

// ---------------------------------------------------------------------------
// Search: depth-first, probing at every node.
// ---------------------------------------------------------------------------

// The branch cell: an unknown cell of the line (row or column) with the fewest
// unknown cells; ties inside the line go to the cell whose perpendicular line
// has the fewest unknowns. Fully deterministic.
function branchCell(p, grid) {
  const { W, H } = p;
  let bestCell = -1;
  let bestLineUnknowns = Infinity;
  let bestPerpUnknowns = Infinity;
  const consider = (cell, lineUnknowns, perpUnknowns) => {
    if (lineUnknowns < bestLineUnknowns || (lineUnknowns === bestLineUnknowns && perpUnknowns < bestPerpUnknowns)) {
      bestLineUnknowns = lineUnknowns;
      bestPerpUnknowns = perpUnknowns;
      bestCell = cell;
    }
  };
  const rowUnknowns = new Int32Array(H);
  const colUnknowns = new Int32Array(W);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        rowUnknowns[y]++;
        colUnknowns[x]++;
      }
    }
  }
  for (let y = 0; y < H; y++) {
    if (rowUnknowns[y] === 0) continue;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) consider(y * W + x, rowUnknowns[y], colUnknowns[x]);
    }
  }
  for (let x = 0; x < W; x++) {
    if (colUnknowns[x] === 0) continue;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === UNKNOWN) consider(y * W + x, colUnknowns[x], rowUnknowns[y]);
    }
  }
  return bestCell;
}

// Depth-first search from a propagated, stuck grid. Returns a solved grid or null.
// `deadline` is a wall-clock brake (ms epoch); the counted budget is the real limit.
function dfs(p, grid, budget, deadline) {
  const { W, H } = p;
  const cell = branchCell(p, grid);
  if (cell < 0) return null;
  for (const v of [FILLED, EMPTY]) {
    if (budget.left <= 0 || Date.now() > deadline) return null;
    const g = grid.slice();
    g[cell] = v;
    const status = probe(p, g, budget, deadline);
    if (status === 'solved') return g;
    if (status === 'stuck') {
      const r = dfs(p, g, budget, deadline);
      if (r) return r;
    }
    if (status === 'out') return null;
  }
  return null;
}

// Solve one puzzle. {grid, solved}: grid is complete when solved, else the
// furthest-propagated partial grid (unknowns remain UNKNOWN).
// The puzzle flipped vertically: rows in reverse order, every column clue
// reversed. Row-sequential search on the flip walks a genuinely different
// tree, at no cost but a transform of the answer back.
function flipVertical(p) {
  return {
    W: p.W,
    H: p.H,
    rowClues: p.rowClues.slice().reverse(),
    colClues: p.colClues.map((c) => c.slice().reverse()),
  };
}

function unflipVertical(p, grid) {
  const { W, H } = p;
  const out = new Int8Array(W * H);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) out[y * W + x] = grid[(H - 1 - y) * W + x];
  }
  return out;
}

// ---------------------------------------------------------------------------
// Line-snap local search (the big-tier attack).
//
// State: a complete binary grid. Energy: the sum over every row and column of
// the line's DP distance — the minimum number of cell flips that would make
// that line, on its own, satisfy its clue (exact, via the line automaton).
// Energy 0 is exactly a solution. A move picks a violated line and resamples
// its pattern from the automaton's own distribution, weighted toward the
// current bits (weight MW per mismatching cell), then accepts by the exact
// energy delta under a cooling schedule. Everything is driven by a seeded
// PRNG and a counted move budget, so runs are byte-identical; the wall clock
// is only a brake. On the 60–70 tier this descends from ~900 to ~130–200 but
// has never reached 0 in testing — it is a best-effort phase behind the exact
// solvers, kept because any grid it does finish is a full 100,000 points.
// ---------------------------------------------------------------------------

// Restricted-state line automaton: state j * (maxRun + 2) + r means j blocks
// are closed and the current open run has length r (0 = between blocks).
function buildSnapLine(clue) {
  const k = clue.length;
  const maxRun = k === 0 ? 0 : Math.max(...clue);
  const stride = maxRun + 2;
  const S = (k + 1) * stride;
  const onEmpty = new Int32Array(S).fill(-1);
  const onFill = new Int32Array(S).fill(-1);
  const accept = new Uint8Array(S);
  for (let j = 0; j <= k; j++) {
    for (let r = 0; r <= maxRun; r++) {
      const s = j * stride + r;
      if (r === 0) {
        onEmpty[s] = s;
        if (j < k) onFill[s] = j * stride + 1;
      } else if (j < k) {
        if (r === clue[j]) onEmpty[s] = (j + 1) * stride;
        if (r < clue[j]) onFill[s] = j * stride + r + 1;
      }
      accept[s] = r === 0 ? (j === k ? 1 : 0) : j === k - 1 && r === clue[j] ? 1 : 0;
    }
  }
  return { S, onEmpty, onFill, accept };
}

// Min Hamming distance from bits[0..L) to any valid pattern of the line.
// dp is a scratch Float64Array of (L + 1) * S.
function snapLineDist(line, bits, L, dp) {
  const { S, onEmpty, onFill, accept } = line;
  const INF = 1e9;
  for (let s = 0; s < S; s++) dp[L * S + s] = accept[s] ? 0 : INF;
  for (let i = L - 1; i >= 0; i--) {
    const b = bits[i];
    const row = i * S, nxt = (i + 1) * S;
    for (let s = 0; s < S; s++) {
      let best = INF;
      const te = onEmpty[s], tf = onFill[s];
      if (te >= 0) { const c = b + dp[nxt + te]; if (c < best) best = c; }
      if (tf >= 0) { const c = 1 - b + dp[nxt + tf]; if (c < best) best = c; }
      dp[row + s] = best;
    }
  }
  return dp[0];
}

// Sample a valid pattern from the automaton's distribution: each cell whose
// sampled value differs from the current bit costs a factor MW (0 < MW < 1).
// Writes into pat (length L), returns it.
function snapSample(line, bits, L, MW, rng, dp, pat) {
  const { S, onEmpty, onFill, accept } = line;
  for (let s = 0; s < S; s++) dp[L * S + s] = accept[s] ? 1 : 0;
  for (let i = L - 1; i >= 0; i--) {
    const w0 = bits[i] ? MW : 1, w1 = bits[i] ? 1 : MW;
    const row = i * S, nxt = (i + 1) * S;
    for (let s = 0; s < S; s++) {
      let sum = 0;
      const te = onEmpty[s], tf = onFill[s];
      if (te >= 0) sum += w0 * dp[nxt + te];
      if (tf >= 0) sum += w1 * dp[nxt + tf];
      dp[row + s] = sum;
    }
  }
  let s = 0;
  for (let i = 0; i < L; i++) {
    const te = onEmpty[s], tf = onFill[s];
    const w0 = te >= 0 ? (bits[i] ? MW : 1) * dp[(i + 1) * S + te] : 0;
    const w1 = tf >= 0 ? (bits[i] ? 1 : MW) * dp[(i + 1) * S + tf] : 0;
    if (w0 + w1 <= 0) { pat[i] = 0; if (te >= 0) s = te; continue; }
    if (rng() * (w0 + w1) < w1) { pat[i] = 1; s = tf; } else { pat[i] = 0; s = te; }
  }
  return pat;
}

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// One snap chain: `moves` counted moves from a sampled start. Returns
// { bits, cost } with the best grid seen (cost = total DP distance).
function snapChain(p, rowLines, colLines, moves, seed, deadline) {
  const { W, H } = p;
  const rng = mulberry32(seed);
  const MW = 0.12;
  const maxL = Math.max(W, H);
  const maxS = Math.max(...rowLines.map((l) => l.S), ...colLines.map((l) => l.S));
  const dpD = new Float64Array((maxL + 1) * maxS);
  const dpW = new Float64Array((maxL + 1) * maxS);
  const bits = new Uint8Array(maxL);
  const pat = new Uint8Array(maxL);
  const grid = new Uint8Array(W * H);
  // Start: sample each row from the uniform pattern distribution (MW = 1).
  for (let y = 0; y < H; y++) {
    snapSample(rowLines[y], bits, W, 1, rng, dpW, pat);
    for (let x = 0; x < W; x++) grid[y * W + x] = pat[x];
  }
  const rowDist = new Int32Array(H), colDist = new Int32Array(W);
  let total = 0;
  for (let y = 0; y < H; y++) { for (let x = 0; x < W; x++) bits[x] = grid[y * W + x]; rowDist[y] = snapLineDist(rowLines[y], bits, W, dpD); total += rowDist[y]; }
  for (let x = 0; x < W; x++) { for (let y = 0; y < H; y++) bits[y] = grid[y * W + x]; colDist[x] = snapLineDist(colLines[x], bits, H, dpD); total += colDist[x]; }
  let best = total;
  const bestGrid = Uint8Array.from(grid);
  for (let m = 0; m < moves; m++) {
    if (total === 0) break;
    if ((m & 4095) === 0 && Date.now() > deadline) break;
    const T = 0.9 * Math.pow(0.02 / 0.9, m / moves);
    if (rng() < 0.5) {
      const y = (rng() * H) | 0;
      if (rowDist[y] === 0 && rng() < 0.9) continue;
      for (let x = 0; x < W; x++) bits[x] = grid[y * W + x];
      snapSample(rowLines[y], bits, W, MW, rng, dpW, pat);
      let delta = -rowDist[y];
      const changed = [];
      for (let x = 0; x < W; x++) if (pat[x] !== bits[x]) changed.push(x);
      const oldCol = changed.map((x) => colDist[x]);
      for (const x of changed) grid[y * W + x] = pat[x];
      for (let j = 0; j < changed.length; j++) {
        const x = changed[j];
        for (let yy = 0; yy < H; yy++) bits[yy] = grid[yy * W + x];
        const nd = snapLineDist(colLines[x], bits, H, dpD);
        delta += nd - oldCol[j];
        changed[j] = [x, nd];
      }
      if (delta <= 0 || rng() < Math.exp(-delta / T)) {
        for (const [x, nd] of changed) colDist[x] = nd;
        rowDist[y] = 0;
        total += delta;
        if (total < best) { best = total; bestGrid.set(grid); }
      } else {
        for (const [x] of changed) grid[y * W + x] ^= 1;
      }
    } else {
      const x = (rng() * W) | 0;
      if (colDist[x] === 0 && rng() < 0.9) continue;
      for (let y = 0; y < H; y++) bits[y] = grid[y * W + x];
      snapSample(colLines[x], bits, H, MW, rng, dpW, pat);
      let delta = -colDist[x];
      const changed = [];
      for (let y = 0; y < H; y++) if (pat[y] !== bits[y]) changed.push(y);
      const oldRow = changed.map((y) => rowDist[y]);
      for (const y of changed) grid[y * W + x] = pat[y];
      for (let j = 0; j < changed.length; j++) {
        const y = changed[j];
        for (let xx = 0; xx < W; xx++) bits[xx] = grid[y * W + xx];
        const nd = snapLineDist(rowLines[y], bits, W, dpD);
        delta += nd - oldRow[j];
        changed[j] = [y, nd];
      }
      if (delta <= 0 || rng() < Math.exp(-delta / T)) {
        for (const [y, nd] of changed) rowDist[y] = nd;
        colDist[x] = 0;
        total += delta;
        if (total < best) { best = total; bestGrid.set(grid); }
      } else {
        for (const [y] of changed) grid[y * W + x] ^= 1;
      }
    }
  }
  return { bits: bestGrid, cost: best };
}

// Big-tier pipeline: a quick row-generation dive (easy instances of the tier
// still fall to it), then two snap chains, then the exact probing search with
// whatever counted budget remains. Returns a complete grid or null.
function solveBig(p, budget, deadline, seedBase) {
  const quick = rowSolveEntry(p, 800_000, deadline);
  if (quick) return quick;
  if (Date.now() > deadline) return null;
  const rowLines = p.rowClues.map(buildSnapLine);
  const colLines = p.colClues.map(buildSnapLine);
  let best = null;
  for (let c = 0; c < 2; c++) {
    const r = snapChain(p, rowLines, colLines, 18_000, seedBase + c * 7919, deadline);
    if (!best || r.cost < best.cost) best = r;
    if (best.cost === 0) break;
    if (Date.now() > deadline) break;
  }
  if (best && best.cost === 0) {
    const out = new Int8Array(p.W * p.H);
    for (let i = 0; i < out.length; i++) out[i] = best.bits[i] === 1 ? FILLED : EMPTY;
    if (verify(p, out)) return out;
  }
  if (budget.left <= 0 || Date.now() > deadline) return null;
  // Exact fallback on this tier gets a capped sub-budget: the full line
  // budget here has never finished a big instance (the kit's own reference
  // search failed in 35+ minutes), and the seconds are worth more as wall
  // margin. A capped probe still catches an atypically easy instance.
  const sub = new Budget(Math.min(30_000, budget.left));
  const grid = new Int8Array(p.W * p.H);
  const status = probe(p, grid, sub, deadline);
  let found = null;
  if (status === 'solved') found = grid;
  else if (status === 'stuck') found = dfs(p, grid, sub, deadline);
  budget.spend(sub.used);
  return found;
}

// One puzzle, inside its own wall slice (a share of the set's wall, so no
// single puzzle can starve the rest): row-sequential search on both vertical
// orientations first (counted steps), then probing depth-first search with
// the remaining counted line budget.
function solvePuzzle(p, budget, deadline, stepCap) {
  if (p.W * p.H >= 3000) {
    // Big tier: the v2 pipeline (quick dive, snap chains, exact fallback).
    const seedBase = 1000003 + p.W * 131 + p.H * 17;
    const g = solveBig(p, budget, deadline, seedBase);
    if (g) return { grid: g, solved: true };
    return { grid: new Int8Array(p.W * p.H), solved: false };
  }
  const viaRows = rowSolveEntry(p, stepCap, deadline);
  if (viaRows) return { grid: viaRows, solved: true };
  if (Date.now() <= deadline) {
    const flipped = flipVertical(p);
    const viaFlip = rowSolveEntry(flipped, stepCap, deadline);
    if (viaFlip) return { grid: unflipVertical(p, viaFlip), solved: true };
  }
  if (budget.left <= 0 || Date.now() > deadline) return { grid: new Int8Array(p.W * p.H), solved: false };
  const { W, H } = p;
  const grid = new Int8Array(W * H);
  const status = probe(p, grid, budget, deadline);
  if (status === 'solved') return { grid, solved: true };
  if (status !== 'stuck') return { grid, solved: false };
  const found = dfs(p, grid, budget, deadline);
  if (found) return { grid: found, solved: true };
  return { grid, solved: false };
}

// ---------------------------------------------------------------------------
// Row-sequential search (the primary solver for loose, random puzzles).
//
// Rows are assigned top to bottom. Each column carries an automaton state
// (blocks closed, open run length); a precomputed table says whether a state
// can still complete its clue in the rows that remain. A row is generated cell
// by cell under its own clue automaton, and every cell must keep its column
// state legal and completable, so a wrong row is rejected within a few cells
// instead of deep in the tree. Steps are counted (deterministic budget).
// ---------------------------------------------------------------------------

// Column automaton transition: from state (b, r) — b blocks closed, open run r
// (r > 0 means block b is under way and must end at exactly clue[b]) — on cell
// value v. Returns the packed next state (b' * stride + r') or -1 when illegal.
// stride is maxBlock + 1, so r' <= maxBlock always fits.
function colStep(clue, k, stride, b, r, v) {
  if (v === EMPTY) {
    if (r === 0) return b * stride;
    return r === clue[b] ? (b + 1) * stride : -1;
  }
  // FILLED
  if (r === 0) return b < k ? b * stride + 1 : -1;
  return r < clue[b] ? b * stride + r + 1 : -1;
}

// canComplete[state * (H + 1) + rem]: the column can still finish its clue with
// `rem` rows left from `state`. Filled by DP over rem.
function columnTables(clue, H) {
  const k = clue.length;
  const maxBlock = k === 0 ? 0 : Math.max(...clue);
  const stride = maxBlock + 1;
  const states = (k + 1) * stride;
  const can = new Uint8Array(states * (H + 1));
  for (let b = 0; b <= k; b++) {
    for (let r = 0; r <= maxBlock; r++) {
      const ok = r === 0 ? b === k : b === k - 1 && r === clue[b];
      can[(b * stride + r) * (H + 1)] = ok ? 1 : 0;
    }
  }
  for (let rem = 1; rem <= H; rem++) {
    for (let b = 0; b <= k; b++) {
      for (let r = 0; r <= maxBlock; r++) {
        if (r > 0 && (b >= k || r > clue[b])) continue; // unreachable state
        let ok = 0;
        for (const v of [FILLED, EMPTY]) {
          const ns = colStep(clue, k, stride, b, r, v);
          if (ns >= 0 && can[ns * (H + 1) + rem - 1] === 1) {
            ok = 1;
            break;
          }
        }
        can[(b * stride + r) * (H + 1) + rem] = ok;
      }
    }
  }
  return { can, stride, k, clue };
}

// Solve with rows as the generation direction. Returns a complete grid or null
// (budget spent / brake hit / no solution — the last cannot happen on a drawn
// instance, which always has its planted solution).
function rowSolve(p, stepCap, deadline) {
  const { W, H, rowClues, colClues } = p;
  const tables = colClues.map((c) => columnTables(c, H));
  const colState = new Int32Array(W); // packed (b * stride + r), all zero
  const grid = new Int8Array(W * H);
  let steps = 0;
  let aborted = false;

  // Suffix sums of each row clue, for the room-left pruning in generation.
  const rowSuffix = rowClues.map((clue) => {
    const suf = new Int32Array(clue.length + 1);
    for (let j = clue.length - 1; j >= 0; j--) suf[j] = suf[j + 1] + clue[j];
    return suf;
  });

  function dfsRow(y) {
    if (aborted) return false;
    if (y === H) return true;
    const clue = rowClues[y];
    const m = clue.length;
    const suf = rowSuffix[y];
    const remAfter = H - y - 1;
    const base = y * W;

    // Generate row y cell by cell. j: blocks closed; run: open run length.
    function gen(x, j, run) {
      if (aborted) return false;
      if (++steps > stepCap || ((steps & 8191) === 0 && Date.now() > deadline)) {
        aborted = true;
        return false;
      }
      if (x === W) {
        const accepting = run === 0 ? j === m : j === m - 1 && run === clue[j];
        if (!accepting) return false;
        // On failure dfsRow has restored colState to this row's entry state
        // (every gen frame restores its own cell, and the row below restores
        // its own), which is exactly this frame's entry state too.
        if (dfsRow(y + 1)) return true;
        return false;
      }
      // Room left for the rest of this row's clue, counting the current cell.
      const cellsLeft = W - x;
      let need;
      if (run > 0) need = clue[j] - run + suf[j + 1] + (j < m - 1 ? m - 1 - j : 0);
      else need = suf[j] + Math.max(0, m - j - 1);
      if (cellsLeft < need) return false;
      const t = tables[x];
      const st = colState[x];
      const cb = (st / t.stride) | 0;
      const cr = st % t.stride;
      for (const v of [FILLED, EMPTY]) {
        // Row automaton.
        let nj = j;
        let nrun = run;
        if (v === FILLED) {
          if (run === 0) {
            if (j >= m) continue;
            nrun = 1;
          } else {
            if (run >= clue[j]) continue;
            nrun = run + 1;
          }
        } else {
          if (run > 0) {
            if (run !== clue[j]) continue;
            nj = j + 1;
            nrun = 0;
          }
        }
        // Column automaton + completability in the rows below.
        const ns = colStep(t.clue, t.k, t.stride, cb, cr, v);
        if (ns < 0) continue;
        if (t.can[ns * (H + 1) + remAfter] !== 1) continue;
        grid[base + x] = v;
        colState[x] = ns;
        if (gen(x + 1, nj, nrun)) return true;
        colState[x] = st;
        if (aborted) return false;
      }
      return false;
    }
    return gen(0, 0, 0);
  }

  if (!dfsRow(0)) return null;
  return verify(p, grid) ? grid : null;
}

// rowSolve works on whichever orientation makes the generation rows shorter:
// it transposes the puzzle when width > height and transposes the answer back.
function rowSolveEntry(p, stepCap, deadline) {
  if (p.W <= p.H) return rowSolve(p, stepCap, deadline);
  const t = { W: p.H, H: p.W, rowClues: p.colClues, colClues: p.rowClues };
  const g = rowSolve(t, stepCap, deadline);
  if (!g) return null;
  const out = new Int8Array(p.W * p.H);
  for (let y = 0; y < p.H; y++) {
    for (let x = 0; x < p.W; x++) out[y * p.W + x] = g[x * p.H + y];
  }
  return out;
}

// ---------------------------------------------------------------------------
// I/O.
// ---------------------------------------------------------------------------

function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [W, H] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return {
    W,
    H,
    rowClues: lines.slice(1, 1 + H).map(clue),
    colClues: lines.slice(1 + H, 1 + H + W).map(clue),
  };
}

function gridText(p, grid) {
  const out = [];
  for (let y = 0; y < p.H; y++) {
    let row = '';
    const base = y * p.W;
    for (let x = 0; x < p.W; x++) row += grid[base + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Deterministic work budgets, counted in line solves (probing search) and in
// row-generation steps (row-sequential search). Every puzzle gets the same
// line budget — the medium puzzles are the ones that spend it, and a
// proportional share would short-change exactly them. The wall clock is a
// brake only: the whole run aims to stop by 52 s of the 60 s budget, and each
// puzzle also gets a wall slice proportional to its area (floored and capped)
// so one hard puzzle cannot starve the rest; the counted budgets are sized
// to run out first on an unshared CPU.
const TOTAL_LINE_BUDGET = 1_300_000;
const LINE_BUDGET_PER_PUZZLE = 130_000;
const WALL_BRAKE_MS = 52_000;

const startedAt = Date.now();
const deadline = startedAt + WALL_BRAKE_MS;

const ids = readdirSync(INPUT_DIR).sort();
const puzzles = ids.map((id) => ({ id, p: readPuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8')) }));
// Small puzzles first: their points are banked before the big ones spend budget.
// (Output order on disk does not matter; each answer lands in its own directory.)
const order = puzzles.slice().sort((a, b) => a.p.W * a.p.H - b.p.W * b.p.H || (a.id < b.id ? -1 : 1));
const totalArea = order.reduce((s, e) => s + e.p.W * e.p.H, 0);
const shared = new Budget(TOTAL_LINE_BUDGET);

for (const { id, p } of order) {
  const area = p.W * p.H;
  const budget = new Budget(Math.min(LINE_BUDGET_PER_PUZZLE, shared.left));
  const stepCap = Math.min(8_000_000, Math.max(200_000, area * 1500));
  const sliceMs = Math.min(20_000, Math.max(6_000, Math.floor((WALL_BRAKE_MS * area) / totalArea)));
  const puzzleDeadline = Math.min(deadline, Date.now() + sliceMs);
  const before = budget.used;
  const { grid } = solvePuzzle(p, budget, puzzleDeadline, stepCap);
  shared.spend(budget.used - before);
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(p, grid));
}
