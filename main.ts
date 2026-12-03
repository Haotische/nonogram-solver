// Nonogram solver entry for make.fun's nonogram-solver-01.
//
// Reads every instance under MAKEFUN_INPUT_DIR (default /input): <id>/puzzle.txt holds
// "<width> <height>", then the row clues (top to bottom), then the column clues (left to
// right), block lengths separated by spaces, an empty line's clue written "0". Writes
// <id>/solution.txt under MAKEFUN_OUTPUT_DIR (default /output): one line per row of '#'
// (filled) and '.' (empty), a newline after each line.
//
// Method, per puzzle, with fixed work budgets:
//   1. Row-sequential search: rows are generated top to bottom under their clue
//      automata while every column carries an automaton state plus a table of
//      whether that state can still complete its clue in the rows remaining.
//      Tried on the puzzle and on its vertical flip (a different tree).
//   2. Probing depth-first search: exact per-line placement DP (forward/backward
//      automaton over the clue blocks) drives row/column propagation; probing
//      tries every unknown cell both ways and adopts what survives; whatever
//      stays unknown is settled by depth-first search with probing at every
//      node, branching on a cell of the most constrained line.
//   Big puzzles (area >= 3000) alternate weighted line projections between a
//   row-valid grid and a column-valid grid. Restarts perturb the best pair,
//   and an exact search unlocks rectangles around sparse disagreements.
// Search limits are fixed counts. Unfinished instances get a best-effort grid.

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
function propagate(p, grid, dirtyRows, dirtyCols, budget, checkComplete = false, memo) {
  const { W, H, rowClues, colClues } = p;
  const rowBuf = memo?.rowBuf ?? new Int8Array(W);
  const rowOut = memo?.rowOut ?? new Int8Array(W);
  const colBuf = memo?.colBuf ?? new Int8Array(H);
  const colOut = memo?.colOut ?? new Int8Array(H);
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
      if (unknown === 0 && !checkComplete) continue;
      if (!budget.spend(1)) return 'out';
      if (!(memo ? memo.solve(y, rowBuf, rowClues[y], rowOut) : solveLineInto(rowBuf, rowClues[y], rowOut))) return 'contradiction';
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
      if (unknown === 0 && !checkComplete) continue;
      if (!budget.spend(1)) return 'out';
      if (!(memo ? memo.solve(H + x, colBuf, colClues[x], colOut) : solveLineInto(colBuf, colClues[x], colOut))) return 'contradiction';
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
function probe(p, grid, budget) {
  const { W, H } = p;
  const dr0 = new Uint8Array(H).fill(1);
  const dc0 = new Uint8Array(W).fill(1);
  let status = propagate(p, grid, dr0, dc0, budget);
  if (status !== 'stuck') return status;
  for (;;) {
    let moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (budget.left <= 0) return 'out';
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
function dfs(p, grid, budget) {
  const { W, H } = p;
  const cell = branchCell(p, grid);
  if (cell < 0) return null;
  for (const v of [FILLED, EMPTY]) {
    if (budget.left <= 0) return null;
    const g = grid.slice();
    g[cell] = v;
    const status = probe(p, g, budget);
    if (status === 'solved') return g;
    if (status === 'stuck') {
      const r = dfs(p, g, budget);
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
function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Nearest binary line to a real vector. Each black cell contributes 2*z-1
// to the negative squared distance, so maximize the sum over chosen blocks.
// A block starts at its packed position plus a nondecreasing slack offset.
function projectionLine(clue, length) {
  const start = new Int16Array(clue.length);
  let packed = 0;
  for (let j = 0; j < clue.length; j++) {
    start[j] = packed;
    packed += clue[j] + 1;
  }
  return { clue, start, stride: length - packed + 2 };
}

function projectLine(input, offset, step, length, line, out, prefix, dp, take) {
  const { clue, start, stride } = line;
  prefix[0] = 0;
  for (let i = 0, cell = offset; i < length; i++, cell += step) {
    prefix[i + 1] = prefix[i] + input[cell];
    out[cell] = 0;
  }
  // All feasible patterns have the same black count, so the -1 term cancels.
  for (let j = 0; j < clue.length; j++) {
    const row = j * stride;
    const len = clue[j];
    let best = -Infinity;
    for (let s = 0; s < stride; s++) {
      const begin = start[j] + s;
      const value = prefix[begin + len] - prefix[begin] + (j === 0 ? 0 : dp[row - stride + s]);
      if (value > best) {
        best = value;
        take[row + s] = s;
      } else {
        take[row + s] = take[row + s - 1];
      }
      dp[row + s] = best;
    }
  }
  let slack = stride - 1;
  for (let j = clue.length - 1; j >= 0; j--) {
    slack = take[j * stride + slack];
    let cell = offset + (start[j] + slack) * step;
    for (let k = 0; k < clue[j]; k++, cell += step) out[cell] = 1;
  }
}

// Freeze agreements outside a neighborhood of the current mismatches.
// Search the remaining cells, with a small fixed cap per neighborhood.
function closeAgreement(p, a, b) {
  const { W, H } = p;
  const mismatches = [];
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) mismatches.push(i);
  const budget = new Budget(65000);
  let nodes = 0;
  function search(grid, rows, cols) {
    if (++nodes > 1200 || budget.left <= 0) return null;
    const status = propagate(p, grid, rows, cols, budget);
    if (status === 'solved') return grid;
    if (status !== 'stuck') return null;
    const cell = branchCell(p, grid);
    const preferred = a[cell] ? FILLED : EMPTY;
    for (const value of [preferred, 3 - preferred]) {
      const next = grid.slice();
      next[cell] = value;
      rows.fill(0);
      cols.fill(0);
      rows[(cell / W) | 0] = 1;
      cols[cell % W] = 1;
      const solved = search(next, rows, cols);
      if (solved) return solved;
    }
    return null;
  }
  for (const radius of [1, 2, 3, 5, 8, 12, 17]) {
    if (budget.left <= 0) break;
    nodes = 0;
    const grid = Int8Array.from(a, value => value ? FILLED : EMPTY);
    for (const cell of mismatches) {
      const x = cell % W;
      const y = (cell / W) | 0;
      for (let k = -radius; k <= radius; k++) {
        if (x + k >= 0 && x + k < W) grid[cell + k] = UNKNOWN;
        if (y + k >= 0 && y + k < H) for (let dx = Math.max(-radius, -x); dx <= Math.min(radius, W - x - 1); dx++) grid[cell + k * W + dx] = UNKNOWN;
      }
    }
    const solved = search(grid, new Uint8Array(H).fill(1), new Uint8Array(W).fill(1));
    if (solved) return solved;
  }
  return null;
}

// Keep two grids, one always satisfying rows and the other columns. Optimize
// their agreement by replacing a complete line with its weighted best response.
// Repeatedly penalize disagreements to leave a local minimum.
function agreementSearch(p, seed, attempts) {
  const { W, H } = p;
  const size = W * H;
  const rng = mulberry32(seed);
  const lines = p.rowClues.map((clue, y) => ({offset: y * W, step: 1, length: W, line: projectionLine(clue, W)}))
    .concat(p.colClues.map((clue, x) => ({offset: x, step: W, length: H, line: projectionLine(clue, H)})));
  const a = new Uint8Array(size);
  const b = new Uint8Array(size);
  const best = new Int8Array(size); const bestB = new Uint8Array(size);
  const weight = new Float64Array(size);
  const input = new Float64Array(size);
  const prefix = new Float64Array(Math.max(W,H) + 1);
  const capacity = Math.max(...lines.map(({line}) => line.clue.length * line.stride));
  const dp = new Float64Array(capacity);
  const take = new Int16Array(capacity);
  let bestGap = size + 1;
  function update(index, other, own, noise, checkAgreement = false) {
    const {offset, step, length, line} = lines[index];
    if (checkAgreement) { let same=true; for(let pos=0,i=offset;pos<length;pos++,i+=step) if(other[i]!==own[i]) {same=false;break;} if(same) {for(let pos=0;pos<length;pos++)rng();return;} }
    for (let pos = 0, i = offset; pos < length; pos++, i += step) {
      input[i] = (2 * other[i] - 1) * weight[i] + noise * (rng() - 0.5);
    }
    projectLine(input, offset, step, length, line, own, prefix, dp, take);
  }
  for (let attempt = 0; attempt < attempts; attempt++) {
    weight.fill(1);
    for (let i = 0; i < size; i++) a[i] = (attempt % 9 === 0 || rng() < (0.02 + (attempt % 9) * 0.009)) ? (rng() < 0.5 ? 0 : 1) : (best[i] === FILLED ? 1 : 0);
    if (attempt < 18 || bestGap > 56) { for (let x = 0; x < W; x++) update(H + x, a, b, 0.25); } else { b.set(bestB); const radius = 1 + attempt % 5; for(let i=0;i<size;i++) if ((best[i]===FILLED?1:0)!==bestB[i]) { const x=i%W; const y=(i/W)|0; for(let d=-radius;d<=radius;d++){ if(x+d>=0&&x+d<W&&rng()<0.3)b[i+d]^=1; if(y+d>=0&&y+d<H&&rng()<0.3)b[i+d*W]^=1; } weight[i]=1+attempt%4; } }
    for (let sweep = 0; sweep < 360; sweep++) {
      const noise = 0.25 + (sweep % 19 === 0 ? 0.4 : 0);
      for (let y = 0; y < H; y++) update(y, b, a, noise, sweep > 0);
      for (let x = 0; x < W; x++) update(H + x, a, b, noise, sweep > 0);
      let gap = 0;
      for (let i = 0; i < size; i++) {
        const mismatch = a[i] ^ b[i];
        gap += mismatch;
        weight[i] = 1 + 0.99 * (weight[i] - 1) + mismatch * 0.18;
      }
      if (gap < bestGap) {
        bestGap = gap; bestB.set(b);
        for (let i = 0; i < size; i++) best[i] = a[i] ? FILLED : EMPTY;
        if (gap === 0 && verify(p, best)) return { grid: best, solved: true };
        if (gap <= 16) {
          const found = closeAgreement(p, a, b);
          if (found && verify(p, found)) return { grid: found, solved: true };
        }
      }
    }
  }
  if (process.env.NONOGRAM_DIAGNOSTICS === '1') console.error(`${W}x${H} agreement gap ${bestGap}`);
  return { grid: best, solved: false, columnGrid: bestB };
}

// Sum-product on the line's placement DAG. State (block, position) can skip
// a white cell or place the next run and its mandatory white separator.
// Each path represents one legal pattern, weighted by incoming messages.
function beliefLine(clue, cells, incoming, result, scratch) {
  const length = cells.length;
  const stride = length + 1;
  const count = clue.length;
  const states = (count + 1) * stride;
  const { forward, backward, white, black, weights, filledDelta, emptyMass } = scratch;
  forward.fill(0, 0, states);
  backward.fill(0, 0, states);
  for (let i = 0; i < length; i++) {
    white[i] = cells[i] === UNKNOWN ? 1 - incoming[i] : Number(cells[i] === EMPTY);
    black[i] = cells[i] === UNKNOWN ? incoming[i] : Number(cells[i] === FILLED);
  }
  for (let j = 0; j < count; j++) {
    const run = clue[j];
    const separator = j + 1 < count ? 1 : 0;
    const jump = run + separator;
    const row = j * stride;
    for (let i = 0; i + jump <= length; i++) {
      let mass = separator ? white[i + run] : 1;
      for (let k = i; k < i + run; k++) mass *= black[k];
      weights[row + i] = mass;
    }
  }
  forward[0] = 1;
  for (let j = 0; j <= count; j++) {
    const row = j * stride;
    const jump = j < count ? clue[j] + Number(j + 1 < count) : length + 1;
    for (let i = 0; i < length; i++) {
      const at = row + i;
      const mass = forward[at];
      forward[at + 1] += mass * white[i];
      if (i + jump <= length) forward[at + stride + jump] += mass * weights[at];
    }
  }
  const total = forward[states - 1];
  if (!(total > 0)) return false;
  backward[states - 1] = 1;
  filledDelta.fill(0, 0, stride);
  emptyMass.fill(0, 0, length);
  for (let j = count; j >= 0; j--) {
    const row = j * stride;
    const run = clue[j];
    const separator = j + 1 < count ? 1 : 0;
    const jump = j < count ? run + separator : length + 1;
    for (let i = length - 1; i >= 0; i--) {
      const at = row + i;
      const skip = white[i] * backward[at + 1];
      let place = 0;
      if (i + jump <= length) {
        place = weights[at] * backward[at + stride + jump];
        const mass = forward[at] * place;
        filledDelta[i] += mass;
        filledDelta[i + run] -= mass;
        if (separator) emptyMass[i + run] += mass;
      }
      backward[at] = skip + place;
      emptyMass[i] += forward[at] * skip;
    }
  }
  let filledMass = 0;
  for (let i = 0; i < length; i++) {
    filledMass += filledDelta[i];
    if (cells[i] !== UNKNOWN) continue;
    // Divide out the input for this cell to get the factor-to-cell message.
    const filled = Math.max(0, filledMass) / black[i];
    const empty = emptyMass[i] / white[i];
    const norm = filled + empty;
    result[i] = norm > 0 ? filled / norm : 0.5;
  }
  return true;
}

function bpSearch(p, nodeCap, initial, guide) {
  const { W, H } = p;
  const size = W * H;
  const rows = new Uint8Array(H).fill(1);
  const cols = new Uint8Array(W).fill(1);
  // A branch still runs exact propagation to a fixed point. Cap the search
  // by nodes, with a separate, generous ceiling on total line work.
  const budget = new Budget(Math.min(nodeCap * (W + H), 200000));
  const lines = p.rowClues.map((clue, y) => ({ clue, start: y * W, step: 1, length: W }))
    .concat(p.colClues.map((clue, x) => ({ clue, start: x, step: W, length: H })));
  const capacity = Math.max(...lines.map(({ clue, length }) => (clue.length + 1) * (length + 1)));
  const maxLength = Math.max(W, H);
  const scratch = {
    forward: new Float64Array(capacity), backward: new Float64Array(capacity),
    weights: new Float64Array(capacity), white: new Float64Array(maxLength),
    black: new Float64Array(maxLength), emptyMass: new Float64Array(maxLength),
    filledDelta: new Float64Array(maxLength + 1),
  };
  const rowCells = new Int8Array(W);
  const colCells = new Int8Array(H);
  const incoming = new Float64Array(maxLength);
  const outgoing = new Float64Array(maxLength);
  let nodes = 0;
  let deepest = 0;
  const cache = Array.from({ length: W + H }, () => new Map());
  const memo = {
    rowBuf: new Int8Array(W), rowOut: new Int8Array(W),
    colBuf: new Int8Array(H), colOut: new Int8Array(H),
    solve(index, cells, clue, output) {
      const key = String.fromCharCode(...cells);
      const lineCache = cache[index];
      const match = lineCache.get(key);
      if (match !== undefined) {
        if (match === null) return false;
        output.set(match);
        return true;
      }
      const valid = solveLineInto(cells, clue, output);
      if (lineCache.size >= 512) lineCache.clear();
      lineCache.set(key, valid ? output.slice() : null);
      return valid;
    },
  };

  function rankCells(grid, rowMessage, colMessage, iterations) {
    for (let sweep = 0; sweep < iterations; sweep++) {
      for (let l = 0; l < lines.length; l++) {
        const { clue, start, step, length } = lines[l];
        const isRow = l < H;
        const cells = isRow ? rowCells : colCells;
        const source = isRow ? colMessage : rowMessage;
        const target = isRow ? rowMessage : colMessage;
        let unknown = 0;
        for (let i = 0, at = start; i < length; i++, at += step) {
          cells[i] = grid[at];
          const message = source[at];
          if (guide) {
            const prior = guide[at];
            const filled = message * prior;
            const empty = (1 - message) * (1 - prior);
            incoming[i] = filled / (filled + empty);
          } else {
            incoming[i] = message;
          }
          unknown += Number(cells[i] === UNKNOWN);
        }
        if (unknown === 0) continue;
        if (!beliefLine(clue, cells, incoming, outgoing, scratch)) return null;
        for (let i = 0, at = start; i < length; i++, at += step) {
          if (cells[i] !== UNKNOWN) continue;
          const probability = Math.max(0.005, Math.min(0.995, outgoing[i]));
          target[at] = 0.35 * target[at] + 0.65 * probability;
        }
      }
    }
    const ranked = [];
    const uncertainty = new Float64Array(size);
    for (let i = 0; i < size; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const prior = guide ? guide[i] : 0.5;
      const filled = rowMessage[i] * colMessage[i] * prior;
      const empty = (1 - rowMessage[i]) * (1 - colMessage[i]) * (1 - prior);
      uncertainty[i] = Math.abs(filled / (filled + empty) - 0.5);
      ranked.push(i);
    }
    ranked.sort((a, b) => uncertainty[b] - uncertainty[a] || a - b);
    return ranked;
  }

  function dfsBelief(grid, rowPrior, colPrior, depth, parentRanking, nextIndex = 0) {
    if (nodes >= nodeCap || budget.left <= 0) return null;
    nodes++;
    deepest = Math.max(deepest, depth);
    const status = propagate(p, grid, rows, cols, budget, true, memo);
    if (status === 'solved') return grid;
    if (status !== 'stuck') return null;
    // Reuse the parent messages between refreshes. Exact propagation above
    // still processes every branch to a fixed point, including contradictions.
    const refresh = depth === 0 || (nodes & 15) === 0;
    const rowMessage = refresh ? rowPrior.slice() : rowPrior;
    const colMessage = refresh ? colPrior.slice() : colPrior;
    const ranking = refresh ? rankCells(grid, rowMessage, colMessage, depth === 0 ? 8 : 2) : parentRanking;
    if (!ranking) return null;
    let index = refresh ? 0 : nextIndex;
    while (index < ranking.length && grid[ranking[index]] !== UNKNOWN) index++;
    if (index === ranking.length) return null;
    const cell = ranking[index];
    const prior = guide ? guide[cell] : 0.5;
    const filled = rowMessage[cell] * colMessage[cell] * prior;
    const empty = (1 - rowMessage[cell]) * (1 - colMessage[cell]) * (1 - prior);
    const preferred = filled >= empty ? FILLED : EMPTY;
    for (const value of [preferred, 3 - preferred]) {
      const child = grid.slice();
      child[cell] = value;
      rows.fill(0);
      cols.fill(0);
      rows[(cell / W) | 0] = 1;
      cols[cell % W] = 1;
      const found = dfsBelief(child, rowMessage, colMessage, depth + 1, ranking, index + 1);
      if (found) return found;
    }
    return null;
  }
  const neutral = new Float64Array(size).fill(0.5);
  const found = dfsBelief(initial ?? new Int8Array(size), neutral, neutral, 0);
  if (process.env.NONOGRAM_DIAGNOSTICS === '1') {
    console.error(`${W}x${H} BP explored ${nodes} nodes, depth ${deepest}, solved ${Boolean(found)}`);
  }
  return found;
}


// ---------------------------------------------------------------------------
// BP decimation: loopy belief propagation with exact per-line DP messages
// (beliefLine) gives near-certain marginals on these puzzles (only a few
// dozen cells sit near 0.5). Fix every cell beyond 0.99 confidence, run exact
// propagation, refresh BP on the reduced problem, repeat; finish the small
// remainder with probing DFS. All budgets are fixed counts: no clock, no
// randomness. Returns null on any contradiction or budget exhaustion, so the
// caller falls back to the agreement search unchanged.
// ---------------------------------------------------------------------------
function bpDecimateSolve(p) {
  const { W, H } = p;
  const size = W * H;
  const budget = new Budget(60000);
  const lines = p.rowClues.map((clue, y) => ({ clue, start: y * W, step: 1, length: W }))
    .concat(p.colClues.map((clue, x) => ({ clue, start: x, step: W, length: H })));
  const capacity = Math.max(...lines.map(({ clue, length }) => (clue.length + 1) * (length + 1)));
  const maxLength = Math.max(W, H);
  const scratch = {
    forward: new Float64Array(capacity), backward: new Float64Array(capacity),
    weights: new Float64Array(capacity), white: new Float64Array(maxLength),
    black: new Float64Array(maxLength), emptyMass: new Float64Array(maxLength),
    filledDelta: new Float64Array(maxLength + 1),
  };
  const rowCells = new Int8Array(W);
  const colCells = new Int8Array(H);
  const incoming = new Float64Array(maxLength);
  const outgoing = new Float64Array(maxLength);
  const grid = new Int8Array(size);
  const rowMsg = new Float64Array(size).fill(0.5);
  const colMsg = new Float64Array(size).fill(0.5);

  function bpSweep(damp) {
    for (let l = 0; l < lines.length; l++) {
      const { clue, start, step, length } = lines[l];
      const isRow = l < H;
      const cells = isRow ? rowCells : colCells;
      const source = isRow ? colMsg : rowMsg;
      const target = isRow ? rowMsg : colMsg;
      let unknown = 0;
      for (let i = 0, at = start; i < length; i++, at += step) {
        cells[i] = grid[at];
        incoming[i] = source[at];
        unknown += Number(cells[i] === UNKNOWN);
      }
      if (unknown === 0) continue;
      if (!beliefLine(clue, cells, incoming, outgoing, scratch)) return false;
      for (let i = 0, at = start; i < length; i++, at += step) {
        if (cells[i] !== UNKNOWN) continue;
        const pr = Math.max(0.001, Math.min(0.999, outgoing[i]));
        target[at] = damp * target[at] + (1 - damp) * pr;
      }
    }
    return true;
  }

  function marginals() {
    const m = new Float64Array(size);
    for (let i = 0; i < size; i++) {
      if (grid[i] !== UNKNOWN) { m[i] = grid[i] === FILLED ? 1 : 0; continue; }
      const f = rowMsg[i] * colMsg[i];
      const e = (1 - rowMsg[i]) * (1 - colMsg[i]);
      m[i] = f / (f + e);
    }
    return m;
  }

  for (let s = 0; s < 40; s++) if (!bpSweep(0.3)) return null;
  let lastStatus = 'stuck';
  for (let round = 0; round < 8; round++) {
    const m = marginals();
    let changed = 0;
    for (let i = 0; i < size; i++) {
      if (grid[i] !== UNKNOWN) continue;
      if (m[i] > 0.99) { grid[i] = FILLED; changed++; }
      else if (m[i] < 0.01) { grid[i] = EMPTY; changed++; }
    }
    const rows = new Uint8Array(H).fill(1);
    const cols = new Uint8Array(W).fill(1);
    lastStatus = propagate(p, grid, rows, cols, budget, true);
    if (lastStatus === 'solved') return { grid, solved: true };
    if (lastStatus !== 'stuck') return null;
    if (changed === 0) break;
    rowMsg.fill(0.5);
    colMsg.fill(0.5);
    for (let s = 0; s < 20; s++) if (!bpSweep(0.3)) return null;
  }
  if (lastStatus !== 'stuck') return null;
  const g2 = grid.slice();
  const st2 = probe(p, g2, budget);
  if (st2 === 'solved') return { grid: g2, solved: true };
  if (st2 !== 'stuck') return null;
  const found = dfs(p, g2, budget);
  if (found) return { grid: found, solved: true };
  return null;
}

// Search agreement on large instances and use row generation and probing
// on smaller ones. Every solver has fixed work limits.
function solvePuzzle(p, budget, stepCap) {
  if (p.W * p.H >= 3000) {
    const dec = bpDecimateSolve(p);
    if (dec && dec.solved) return dec;
    return agreementSearch(p, 1000003 + p.W * 131 + p.H * 17, p.W * p.H < 4200 ? 31 : 11);
  }
  const viaRows = rowSolveEntry(p, stepCap);
  if (viaRows) return { grid: viaRows, solved: true };
  {
    const flipped = flipVertical(p);
    const viaFlip = rowSolveEntry(flipped, stepCap);
    if (viaFlip) return { grid: unflipVertical(p, viaFlip), solved: true };
  }
  if (budget.left <= 0) return { grid: new Int8Array(p.W * p.H), solved: false };
  const { W, H } = p;
  const grid = new Int8Array(W * H);
  const status = probe(p, grid, budget);
  if (status === 'solved') return { grid, solved: true };
  if (status !== 'stuck') return { grid, solved: false };
  const found = dfs(p, grid, budget);
  if (found) return { grid: found, solved: true };
  // Last resort for the small path: BP-guided DFS with most-confident-first
  // branching (its own fixed line budget; never touches the shared budget).
  const viaBp = bpSearch(p, 24000);
  if (viaBp) return { grid: viaBp, solved: true };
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
function rowSolve(p, stepCap) {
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
      if (++steps > stepCap) {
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
function rowSolveEntry(p, stepCap) {
  if (p.W <= p.H) return rowSolve(p, stepCap);
  const t = { W: p.H, H: p.W, rowClues: p.colClues, colClues: p.rowClues };
  const g = rowSolve(t, stepCap);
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

// Count line solves, row-generation steps, projection sweeps and DFS nodes.
const TOTAL_LINE_BUDGET = 1_300_000;
const LINE_BUDGET_PER_PUZZLE = 130_000;

const ids = readdirSync(INPUT_DIR).sort();
const puzzles = ids.map((id) => ({ id, p: readPuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8')) }));
// Small puzzles first: their points are banked before the big ones spend budget.
// (Output order on disk does not matter; each answer lands in its own directory.)
const order = puzzles.slice().sort((a, b) => a.p.W * a.p.H - b.p.W * b.p.H || (a.id < b.id ? -1 : 1));
const shared = new Budget(TOTAL_LINE_BUDGET);

const pendingBeliefSearch = [];
for (const { id, p } of order) {
  const area = p.W * p.H;
  const budget = new Budget(Math.min(LINE_BUDGET_PER_PUZZLE, shared.left));
  const stepCap = Math.min(8_000_000, Math.max(200_000, area * 1500));
  const before = budget.used;
  const { grid, solved, columnGrid } = solvePuzzle(p, budget, stepCap);
  if (!solved && columnGrid) pendingBeliefSearch.push({ id, p, grid, columnGrid });
  shared.spend(budget.used - before);
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(p, grid));
}

// Widen the unlocked neighborhood around disagreement cells until exact
// propagation admits a branch. Agreement within it remains a soft prior.
function repairWithBelief(p, grid, columnGrid) {
  const { W, H } = p;
  const conflicts = [];
  const guide = new Float64Array(grid.length);
  for (let i = 0; i < grid.length; i++) {
    const filled = grid[i] === FILLED;
    if (Number(filled) !== columnGrid[i]) {
      conflicts.push(i);
      guide[i] = 0.5;
    } else {
      guide[i] = filled ? 0.72 : 0.28;
    }
  }
  for (const radius of [2, 4, 6, 8, 10, 12]) {
    const start = grid.slice();
    for (const cell of conflicts) {
      const x = cell % W;
      const y = (cell / W) | 0;
      for (let row = Math.max(0, y - radius); row <= Math.min(H - 1, y + radius); row++) {
        start.fill(UNKNOWN, row * W + Math.max(0, x - radius), row * W + Math.min(W, x + radius + 1));
      }
    }
    if (!start.some(value => value !== UNKNOWN)) break;
    const found = bpSearch(p, 256, start, guide);
    if (found) return found;
  }
  return null;
}

for (const { id, p, grid, columnGrid } of pendingBeliefSearch) {
  const found = repairWithBelief(p, grid, columnGrid) ?? bpSearch(p, 24_000);
  if (found && verify(p, found)) {
    writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(p, found));
  }
}