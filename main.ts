// Falcon Nonogram Solver — Vivid Falcon Labs (Kim Co.)
//
// A hybrid built for this competition's puzzles: random planted grids at
// roughly 50% density, filtered so line solving alone cannot finish them.
// Three deterministic engines, in order:
//   1. exact line solving (automaton DP) + constraint propagation;
//   2. depth-first search with propagation at every node (tight puzzles);
//   3. min-conflicts local search whose cost is exact: for every line, the
//      minimum number of cell flips that satisfies its clue, computed by
//      the same automaton in min-plus form (loose puzzles, where single
//      guesses force almost nothing and blind search thrashes).
// Everything is budgeted by work (node / step counts), never by the clock,
// and the only randomness is a fixed-seed PRNG, so two executions on the
// same set write byte-identical answers. A grid is only accepted as a
// solution after its clues are recomputed and matched in code.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;

// ---------------------------------------------------------------------------
// The line automaton. A clue (block lengths b0..b(k-1)) becomes:
//   gap states   G_j (id j, j = 0..k): j blocks fully placed, in a gap;
//   run states   R_{j,r}: inside block j with r cells placed (1 <= r <= b_j).
// ---------------------------------------------------------------------------
function buildAutomaton(clue) {
  const k = clue.length;
  let total = k + 1;
  for (const b of clue) total += b;
  const fillNext = new Int32Array(total).fill(-1);
  const emptyNext = new Int32Array(total).fill(-1);
  const runId = (j, r) => {
    let id = k + 1;
    for (let t = 0; t < j; t++) id += clue[t];
    return id + r - 1;
  };
  for (let j = 0; j <= k; j++) {
    emptyNext[j] = j; // a gap stays a gap over an empty cell
    if (j < k) fillNext[j] = runId(j, 1); // a filled cell starts block j
  }
  for (let j = 0; j < k; j++) {
    for (let r = 1; r <= clue[j]; r++) {
      const id = runId(j, r);
      if (r < clue[j]) fillNext[id] = runId(j, r + 1);
      else emptyNext[id] = j + 1; // block complete: an empty cell closes it
    }
  }
  const accept = new Uint8Array(total);
  accept[k] = 1; // all blocks placed, ending in a gap
  if (k > 0) accept[runId(k - 1, clue[k - 1])] = 1; // last block ends at the edge
  return { size: total, fillNext, emptyNext, accept };
}

// Exact line solving over a partially known line, by block DP:
// fwd[j][i] — blocks 0..j-1 fit in the prefix [0, i); bwd[j][i] — blocks
// j..k-1 fit in the suffix [i, n). Prefix sums answer "no FILLED / no EMPTY
// in [a, b)" in O(1), so a line costs O(k * n). A cell can be EMPTY when a
// gap state passes through it in both directions, and FILLED when some
// valid placement of some block covers it (placements marked with a
// difference array). Returns null on contradiction, else the forced value
// of each cell (UNKNOWN where both values remain possible).
let slFwd = new Uint8Array(0);
let slBwd = new Uint8Array(0);
let slEmptyBefore = new Int32Array(0);
let slFilledBefore = new Int32Array(0);

function solveLine(clue, line) {
  const n = line.length;
  const k = clue.length;
  const W1 = n + 1;
  const W2 = n + 2;
  if (slFwd.length < (k + 1) * W1) slFwd = new Uint8Array((k + 1) * W1);
  if (slBwd.length < (k + 1) * W2) slBwd = new Uint8Array((k + 1) * W2);
  if (slEmptyBefore.length < n + 1) {
    slEmptyBefore = new Int32Array(n + 1);
    slFilledBefore = new Int32Array(n + 1);
  }
  const fwd = slFwd;
  const bwd = slBwd;
  const emptyBefore = slEmptyBefore;
  const filledBefore = slFilledBefore;
  for (let i = 0; i < n; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;
  // Boundary cells the recurrences read but never write for this line
  // length (the scratch buffers are shared across calls).
  for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
  for (let j = 0; j < k; j++) bwd[j * W2 + n] = 0;
  for (let i = 0; i <= n; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= n; i++) {
      let ok = fwd[j * W1 + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[(j - 1) * W1 + s - 1] === 1;
      }
      fwd[j * W1 + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + n] !== 1) return null;
  for (let i = 0; i <= n; i++) bwd[k * W2 + i] = noFilled(i, n) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = n - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[j * W2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= n && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < n && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      }
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }
  const out = new Int8Array(n).fill(UNKNOWN);
  const fillMark = new Int32Array(n + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= n; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < n && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < n; c++) {
    run += fillMark[c];
    const canFill = run > 0;
    let canEmpty = false;
    if (line[c] !== FILLED) {
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { canEmpty = true; break; }
      }
    }
    if (!canFill && !canEmpty) return null;
    out[c] = canFill && canEmpty ? UNKNOWN : canFill ? FILLED : EMPTY;
  }
  return out;
}

// Min-plus line DP over a complete line (cells all EMPTY/FILLED): the exact
// minimum number of flips that makes the line satisfy its clue, and for
// every cell the minimum flip count of the whole line with that cell forced
// to EMPTY (f0) or to FILLED (f1) — the gradient local search walks on.
let scratchDist = new Float64Array(0);
let scratchNext = new Float64Array(0);
let scratchF = new Float64Array(0);
let scratchB = new Float64Array(0);

function lineCostData(auto, cells) {
  const n = cells.length;
  const S = auto.size;
  const { fillNext, emptyNext, accept } = auto;
  const INF = 1e9;
  if (scratchF.length < (n + 1) * S) {
    scratchF = new Float64Array((n + 1) * S);
    scratchB = new Float64Array((n + 1) * S);
  }
  const F = scratchF.fill(INF, 0, (n + 1) * S);
  const B = scratchB.fill(INF, 0, (n + 1) * S);
  F[0] = 0;
  for (let i = 0; i < n; i++) {
    const c = cells[i];
    const fi = i * S;
    const ni = fi + S;
    for (let s = 0; s < S; s++) {
      const d = F[fi + s];
      if (d === INF) continue;
      const tf = fillNext[s];
      if (tf >= 0) {
        const nd = d + (c === FILLED ? 0 : 1);
        if (nd < F[ni + tf]) F[ni + tf] = nd;
      }
      const te = emptyNext[s];
      if (te >= 0) {
        const nd = d + (c === EMPTY ? 0 : 1);
        if (nd < F[ni + te]) F[ni + te] = nd;
      }
    }
  }
  let cost = INF;
  for (let s = 0; s < S; s++) if (accept[s] && F[n * S + s] < cost) cost = F[n * S + s];
  for (let s = 0; s < S; s++) if (accept[s]) B[n * S + s] = 0;
  for (let i = n - 1; i >= 0; i--) {
    const c = cells[i];
    const fi = i * S;
    const ni = fi + S;
    for (let s = 0; s < S; s++) {
      let best = INF;
      const tf = fillNext[s];
      if (tf >= 0 && B[ni + tf] !== INF) best = Math.min(best, B[ni + tf] + (c === FILLED ? 0 : 1));
      const te = emptyNext[s];
      if (te >= 0 && B[ni + te] !== INF) best = Math.min(best, B[ni + te] + (c === EMPTY ? 0 : 1));
      B[fi + s] = best;
    }
  }
  const f0 = new Float64Array(n);
  const f1 = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let b0 = INF;
    let b1 = INF;
    const fi = i * S;
    const ni = fi + S;
    for (let s = 0; s < S; s++) {
      const d = F[fi + s];
      if (d === INF) continue;
      const te = emptyNext[s];
      if (te >= 0 && B[ni + te] !== INF) b0 = Math.min(b0, d + B[ni + te] + (cells[i] === EMPTY ? 0 : 1));
      const tf = fillNext[s];
      if (tf >= 0 && B[ni + tf] !== INF) b1 = Math.min(b1, d + B[ni + tf] + (cells[i] === FILLED ? 0 : 1));
    }
    f0[i] = b0;
    f1[i] = b1;
  }
  return { cost, f0, f1 };
}

// ---------------------------------------------------------------------------
// Propagation: a work queue of lines; only lines touched by a changed cell
// are re-solved. Line results are cached per (line, known-pattern).
// Lines are numbered 0..H-1 for rows and H..H+W-1 for columns.
// ---------------------------------------------------------------------------
function patternOf(known, n) {
  let s = '';
  for (let i = 0; i < n; i++) s += String.fromCharCode(97 + known[i] + 1);
  return s;
}

function propagate(P, grid, seedLines) {
  const { W, H } = P;
  const queue = [];
  const inQ = new Uint8Array(W + H);
  const push = (l) => {
    if (!inQ[l]) { inQ[l] = 1; queue.push(l); }
  };
  if (seedLines === null) {
    for (let l = 0; l < W + H; l++) push(l);
  } else {
    for (const l of seedLines) push(l);
  }
  let head = 0;
  const known = new Int8Array(Math.max(W, H));
  while (head < queue.length) {
    const l = queue[head++];
    inQ[l] = 0;
    const isRow = l < H;
    const n = isRow ? W : H;
    if (isRow) {
      const base = l * W;
      for (let x = 0; x < W; x++) known[x] = grid[base + x];
    } else {
      const c = l - H;
      for (let y = 0; y < H; y++) known[y] = grid[y * W + c];
    }
    const key = l + ':' + patternOf(known, n);
    P.work = (P.work ?? 0) + 1; // every line visit costs time, hit or miss
    let res = P.cache.get(key);
    if (res === undefined) {
      res = solveLine(isRow ? P.rowClues[l] : P.colClues[l - P.H], known.subarray(0, n));
      if (P.cache.size > 400000) P.cache.clear();
      P.cache.set(key, res);
    }
    if (res === null) return false;
    for (let i = 0; i < n; i++) {
      if (known[i] !== UNKNOWN || res[i] === UNKNOWN) continue;
      if (isRow) {
        grid[l * W + i] = res[i];
        push(H + i);
      } else {
        grid[i * W + (l - H)] = res[i];
        push(i);
      }
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// Depth-first search: branch on a cell of the most constrained line,
// propagate at every node, backtrack on contradiction. Node-budgeted.
// ---------------------------------------------------------------------------
function pickBranch(P, grid) {
  const { W, H } = P;
  const rowUnknown = new Int32Array(H);
  const colUnknown = new Int32Array(W);
  for (let y = 0; y < H; y++) {
    const base = y * W;
    for (let x = 0; x < W; x++) {
      if (grid[base + x] === UNKNOWN) { rowUnknown[y]++; colUnknown[x]++; }
    }
  }
  let bestLine = -1;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    if (rowUnknown[y] > 0 && rowUnknown[y] < bestCount) { bestCount = rowUnknown[y]; bestLine = y; }
  }
  for (let x = 0; x < W; x++) {
    if (colUnknown[x] > 0 && colUnknown[x] < bestCount) { bestCount = colUnknown[x]; bestLine = H + x; }
  }
  if (bestLine < 0) return null; // no unknowns: solved
  let bx = -1;
  let by = -1;
  let bestCross = Infinity;
  if (bestLine < H) {
    by = bestLine;
    for (let x = 0; x < W; x++) {
      if (grid[by * W + x] === UNKNOWN && colUnknown[x] < bestCross) { bestCross = colUnknown[x]; bx = x; }
    }
  } else {
    bx = bestLine - H;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + bx] === UNKNOWN && rowUnknown[y] < bestCross) { bestCross = rowUnknown[y]; by = y; }
    }
  }
  let filledNeeded = 0;
  for (const b of P.rowClues[by]) filledNeeded += b;
  let filledHave = 0;
  for (let x = 0; x < W; x++) if (grid[by * W + x] === FILLED) filledHave++;
  const ratio = (filledNeeded - filledHave) / rowUnknown[by];
  const order = ratio >= 0.5 ? [FILLED, EMPTY] : [EMPTY, FILLED];
  return { x: bx, y: by, order };
}

function dfs(P, grid) {
  const branch = pickBranch(P, grid);
  if (branch === null) return grid;
  if (++P.nodes > P.budget) { P.exhausted = true; return null; }
  for (const v of branch.order) {
    const next = Int8Array.from(grid);
    next[branch.y * P.W + branch.x] = v;
    if (propagate(P, next, [branch.y, P.H + branch.x])) {
      const solved = dfs(P, next);
      if (solved !== null) return solved;
      if (P.exhausted) return null;
    }
  }
  return null;
}

// ---------------------------------------------------------------------------
// Line-sweep descent. The move: take one line and re-choose ALL its cells
// at once, exactly, by DP over its automaton — where the price of putting
// label v at position p is the exact change that flip causes in the cross
// line through p (from its forced-cost table). The line comes out exactly
// satisfied and the cross damage is minimal, so every applied move strictly
// lowers the total min-flip cost. When no violated line improves, a seeded
// perturbation (flips inside violated lines) restarts the descent; the
// whole search is budgeted by move counts and a fixed-seed PRNG, so runs
// reproduce exactly.
// ---------------------------------------------------------------------------
function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// A random line that satisfies the clue exactly: distribute the slack
// (empty cells beyond the mandatory single separators) over the gaps.
function randomCompletion(clue, n, rng) {
  const cells = new Int8Array(n); // EMPTY everywhere
  const k = clue.length;
  let filled = 0;
  for (const b of clue) filled += b;
  const slack = n - filled - Math.max(0, k - 1);
  const gaps = new Int32Array(k + 1);
  for (let i = 0; i < slack; i++) gaps[(rng() * (k + 1)) | 0]++;
  let pos = 0;
  for (let j = 0; j < k; j++) {
    pos += gaps[j];
    for (let r = 0; r < clue[j]; r++) cells[pos++] = FILLED;
    pos += 1; // mandatory separator (harmless past the last block)
  }
  return cells;
}

// Re-choose every cell of one line optimally against the current grid.
// Returns the total-cost change (negative = improvement) and applies the
// flips when it improves. Cross-line costs are maintained by the caller
// through the returned list of flipped positions.
function optimizeLine(P, grid, rowCost, colCost, line) {
  const { W, H } = P;
  const isRow = line < H;
  const idx = isRow ? line : line - H;
  const n = isRow ? W : H;
  const auto = isRow ? P.rowAuto[idx] : P.colAuto[idx];
  const lineCost = isRow ? rowCost[idx] : colCost[idx];
  // Price of each label at each position, from the cross line's forced table.
  const crossCells = new Int8Array(isRow ? H : W);
  const price = new Float64Array(n * 2); // price[p*2 + v]
  for (let p = 0; p < n; p++) {
    const x = isRow ? p : idx;
    const y = isRow ? idx : p;
    const q = isRow ? y : x; // the cell's position inside its cross line
    if (isRow) {
      for (let yy = 0; yy < H; yy++) crossCells[yy] = grid[yy * W + x];
    } else {
      for (let xx = 0; xx < W; xx++) crossCells[xx] = grid[y * W + xx];
    }
    const data = lineCostData(isRow ? P.colAuto[x] : P.rowAuto[y], crossCells);
    const cur = grid[y * W + x];
    const crossCost = isRow ? colCost[x] : rowCost[y];
    // g_w: the cross line's min flips outside position q among completions
    // with C[q] = w. Setting the cell to v makes the cross line's new cost
    // min(g_v, g_{1-v} + 1); keeping it (v = cur) leaves the cost untouched.
    const g0 = data.f0[q] - (cur !== EMPTY ? 1 : 0);
    const g1 = data.f1[q] - (cur !== FILLED ? 1 : 0);
    price[p * 2 + 0] = Math.min(g0, g1 + 1) - crossCost;
    price[p * 2 + 1] = Math.min(g1, g0 + 1) - crossCost;
  }
  // DP over the line automaton with these label prices.
  const S = auto.size;
  const INF = 1e18;
  let dist = new Float64Array(S).fill(INF);
  dist[0] = 0;
  const parent = new Int32Array((n + 1) * S).fill(-1);
  const parentLabel = new Int8Array((n + 1) * S);
  for (let p = 0; p < n; p++) {
    const next = new Float64Array(S).fill(INF);
    for (let s = 0; s < S; s++) {
      const d = dist[s];
      if (d === INF) continue;
      const tf = auto.fillNext[s];
      if (tf >= 0) {
        const nd = d + price[p * 2 + 1];
        if (nd < next[tf]) { next[tf] = nd; parent[(p + 1) * S + tf] = s; parentLabel[(p + 1) * S + tf] = 1; }
      }
      const te = auto.emptyNext[s];
      if (te >= 0) {
        const nd = d + price[p * 2 + 0];
        if (nd < next[te]) { next[te] = nd; parent[(p + 1) * S + te] = s; parentLabel[(p + 1) * S + te] = 0; }
      }
    }
    dist = next;
  }
  let endState = -1;
  let endCost = INF;
  for (let s = 0; s < S; s++) {
    if (auto.accept[s] && dist[s] < endCost) { endCost = dist[s]; endState = s; }
  }
  if (endState < 0) return { change: 0, flips: [] };
  const change = endCost - lineCost; // the line itself leaves at cost 0
  if (change >= 0) return { change: 0, flips: [] };
  const labels = new Int8Array(n);
  let s = endState;
  for (let p = n - 1; p >= 0; p--) {
    labels[p] = parentLabel[(p + 1) * S + s];
    s = parent[(p + 1) * S + s];
  }
  const flips = [];
  for (let p = 0; p < n; p++) {
    const x = isRow ? p : idx;
    const y = isRow ? idx : p;
    if (grid[y * W + x] !== labels[p]) flips.push({ x, y });
  }
  return { change, flips };
}

function sweepSearch(P, seed, maxPicks, maxPerturb) {
  const { W, H } = P;
  const rng = mulberry32(seed);
  const grid = new Int8Array(W * H);
  for (let y = 0; y < H; y++) grid.set(randomCompletion(P.rowClues[y], W, rng), y * W);
  const lineArr = new Int8Array(Math.max(W, H));
  const costOf = (isRow, idx) => {
    if (isRow) {
      for (let x = 0; x < W; x++) lineArr[x] = grid[idx * W + x];
      return lineCostData(P.rowAuto[idx], lineArr.subarray(0, W)).cost;
    }
    for (let y = 0; y < H; y++) lineArr[y] = grid[y * W + idx];
    return lineCostData(P.colAuto[idx], lineArr.subarray(0, H)).cost;
  };
  const rowCost = new Float64Array(H);
  const colCost = new Float64Array(W);
  let total = 0;
  for (let y = 0; y < H; y++) { rowCost[y] = costOf(true, y); total += rowCost[y]; }
  for (let x = 0; x < W; x++) { colCost[x] = costOf(false, x); total += colCost[x]; }
  let best = Int8Array.from(grid);
  let bestCost = total;
  const stuck = new Set();
  let perturbations = 0;
  let picks = 0;
  while (total > 0 && picks < maxPicks) {
    picks++;
    let line = -1;
    let lineBest = 0;
    for (let y = 0; y < H; y++) if (rowCost[y] > lineBest && !stuck.has(y)) { lineBest = rowCost[y]; line = y; }
    for (let x = 0; x < W; x++) if (colCost[x] > lineBest && !stuck.has(H + x)) { lineBest = colCost[x]; line = H + x; }
    if (line < 0) {
      if (perturbations >= maxPerturb) break;
      perturbations++;
      stuck.clear();
      // Flip a few cells inside violated lines, then recompute their costs.
      const violated = [];
      for (let y = 0; y < H; y++) if (rowCost[y] > 0) violated.push(y);
      for (let x = 0; x < W; x++) if (colCost[x] > 0) violated.push(H + x);
      const flips = 2 + ((rng() * 4) | 0);
      const touchedRows = new Set();
      const touchedCols = new Set();
      for (let f = 0; f < flips; f++) {
        const l = violated[(rng() * violated.length) | 0];
        if (l < H) {
          const x = (rng() * W) | 0;
          grid[l * W + x] = grid[l * W + x] === FILLED ? EMPTY : FILLED;
          touchedRows.add(l);
          touchedCols.add(x);
        } else {
          const y = (rng() * H) | 0;
          grid[y * W + (l - H)] = grid[y * W + (l - H)] === FILLED ? EMPTY : FILLED;
          touchedRows.add(y);
          touchedCols.add(l - H);
        }
      }
      for (const y of touchedRows) { total += costOf(true, y) - rowCost[y]; rowCost[y] = costOf(true, y); }
      for (const x of touchedCols) { total += costOf(false, x) - colCost[x]; colCost[x] = costOf(false, x); }
      if (total < bestCost) { bestCost = total; best = Int8Array.from(grid); }
      continue;
    }
    const { flips } = optimizeLine(P, grid, rowCost, colCost, line);
    if (flips.length === 0) { stuck.add(line); continue; }
    stuck.clear();
    const touchedRows = new Set();
    const touchedCols = new Set();
    for (const { x, y } of flips) {
      grid[y * W + x] = grid[y * W + x] === FILLED ? EMPTY : FILLED;
      touchedRows.add(y);
      touchedCols.add(x);
    }
    // Refresh exactly the affected lines (the optimized line and the cross
    // line of every flipped cell) and fold their deltas into the total.
    for (const y of touchedRows) { const c = costOf(true, y); total += c - rowCost[y]; rowCost[y] = c; }
    for (const x of touchedCols) { const c = costOf(false, x); total += c - colCost[x]; colCost[x] = c; }
    if (total < bestCost) { bestCost = total; best = Int8Array.from(grid); }
  }
  P.lsSteps = (P.lsSteps ?? 0) + picks;
  return { grid: best, cost: bestCost };
}

// Min-plus line DP, cost only (forward pass): the exact minimum number of
// flips that makes a complete line satisfy its clue.
function lineCost(auto, cells) {
  const n = cells.length;
  const S = auto.size;
  const { fillNext, emptyNext, accept } = auto;
  const INF = 1e9;
  if (scratchDist.length < S) {
    scratchDist = new Float64Array(S);
    scratchNext = new Float64Array(S);
  }
  let dist = scratchDist.fill(INF, 0, S);
  let next = scratchNext;
  dist[0] = 0;
  for (let i = 0; i < n; i++) {
    const c = cells[i];
    next.fill(INF);
    for (let s = 0; s < S; s++) {
      const d = dist[s];
      if (d === INF) continue;
      const tf = fillNext[s];
      if (tf >= 0) {
        const nd = d + (c === FILLED ? 0 : 1);
        if (nd < next[tf]) next[tf] = nd;
      }
      const te = emptyNext[s];
      if (te >= 0) {
        const nd = d + (c === EMPTY ? 0 : 1);
        if (nd < next[te]) next[te] = nd;
      }
    }
    const swap = dist;
    dist = next;
    next = swap;
  }
  let cost = INF;
  for (let s = 0; s < S; s++) if (accept[s] && dist[s] < cost) cost = dist[s];
  return cost;
}

// ---------------------------------------------------------------------------
// Simulated annealing on the exact min-flip cost, starting from a complete
// grid. Proposals flip one cell of a randomly chosen violated line; the
// delta is exact (the two affected lines re-scored with the flip); uphill
// moves are accepted with probability exp(-delta / T) on a deterministic
// cooling schedule. Fixed-seed PRNG and a step budget: runs reproduce.
// ---------------------------------------------------------------------------
function anneal(P, grid0, seed, maxSteps) {
  const { W, H } = P;
  const rng = mulberry32(seed);
  const grid = Int8Array.from(grid0);
  const rowArr = new Int8Array(W);
  const colArr = new Int8Array(H);
  const rowCostOf = (y) => {
    for (let x = 0; x < W; x++) rowArr[x] = grid[y * W + x];
    return lineCost(P.rowAuto[y], rowArr);
  };
  const colCostOf = (x) => {
    for (let y = 0; y < H; y++) colArr[y] = grid[y * W + x];
    return lineCost(P.colAuto[x], colArr);
  };
  const rowCost = new Float64Array(H);
  const colCost = new Float64Array(W);
  let total = 0;
  for (let y = 0; y < H; y++) { rowCost[y] = rowCostOf(y); total += rowCost[y]; }
  for (let x = 0; x < W; x++) { colCost[x] = colCostOf(x); total += colCost[x]; }
  let best = Int8Array.from(grid);
  let bestCost = total;
  const violatedRows = [];
  const violatedCols = [];
  let step = 0;
  while (total > 0 && step < maxSteps) {
    step++;
    violatedRows.length = 0;
    violatedCols.length = 0;
    for (let y = 0; y < H; y++) if (rowCost[y] > 0) violatedRows.push(y);
    for (let x = 0; x < W; x++) if (colCost[x] > 0) violatedCols.push(x);
    const pickRow = violatedCols.length === 0 || (violatedRows.length > 0 && rng() < 0.5);
    let x;
    let y;
    if (pickRow) {
      y = violatedRows[(rng() * violatedRows.length) | 0];
      x = (rng() * W) | 0;
    } else {
      x = violatedCols[(rng() * violatedCols.length) | 0];
      y = (rng() * H) | 0;
    }
    const idx = y * W + x;
    grid[idx] = grid[idx] === FILLED ? EMPTY : FILLED;
    const newRow = rowCostOf(y);
    const newCol = colCostOf(x);
    const delta = newRow - rowCost[y] + (newCol - colCost[x]);
    const T = 1.6 * Math.pow(0.12 / 1.6, step / maxSteps) + 0.02;
    if (delta <= 0 || rng() < Math.exp(-delta / T)) {
      total += delta;
      rowCost[y] = newRow;
      colCost[x] = newCol;
      if (total < bestCost) { bestCost = total; best = Int8Array.from(grid); }
    } else {
      grid[idx] = grid[idx] === FILLED ? EMPTY : FILLED; // revert
    }
  }
  P.lsSteps = (P.lsSteps ?? 0) + step;
  return { grid: best, cost: bestCost };
}

// ---------------------------------------------------------------------------
// Probing with consensus. Each unknown cell is tried both ways on a copy
// (set the cell, propagate): a value that contradicts is ruled out and the
// other trial's grid is adopted; when neither contradicts, the cells both
// trials agree on are fixed as well — any solution extends one of the two
// branches and must contain everything that branch's propagation forced.
// Passes repeat until nothing moves. Work is counted in line solves, so the
// budget is a work budget, never a clock.
// ---------------------------------------------------------------------------
function trialGrid(P, grid, idx, value) {
  const g = Int8Array.from(grid);
  g[idx] = value;
  const x = idx % P.W;
  const y = (idx / P.W) | 0;
  if (!propagate(P, g, [y, P.H + x])) return { grid: g, status: 'contradiction' };
  for (const v of g) if (v === UNKNOWN) return { grid: g, status: 'stuck' };
  return { grid: g, status: 'solved' };
}

function probe(P, grid, workBudget) {
  let moved = true;
  while (moved) {
    moved = false;
    for (let idx = 0; idx < grid.length; idx++) {
      if (grid[idx] !== UNKNOWN) continue;
      if ((P.work ?? 0) > workBudget) return 'stuck';
      const a = trialGrid(P, grid, idx, FILLED);
      if (a.status === 'solved') { grid.set(a.grid); return 'solved'; }
      const b = trialGrid(P, grid, idx, EMPTY);
      if (b.status === 'solved') { grid.set(b.grid); return 'solved'; }
      if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
      if (a.status === 'contradiction') { grid.set(b.grid); moved = true; continue; }
      if (b.status === 'contradiction') { grid.set(a.grid); moved = true; continue; }
      let changed = false;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
          grid[i] = a.grid[i];
          changed = true;
        }
      }
      if (changed) {
        if (!propagate(P, grid, null)) return 'contradiction';
        moved = true;
      }
    }
  }
  for (const v of grid) if (v === UNKNOWN) return 'stuck';
  return 'solved';
}

function dfsProbe(P, grid, workBudget) {
  const status = probe(P, grid, workBudget);
  if (status === 'solved') return grid;
  if (status === 'contradiction' || (P.work ?? 0) > workBudget) return null;
  const branch = pickBranch(P, grid);
  if (branch === null) return grid;
  for (const v of branch.order) {
    const next = Int8Array.from(grid);
    next[branch.y * P.W + branch.x] = v;
    if (propagate(P, next, [branch.y, P.H + branch.x])) {
      const solved = dfsProbe(P, next, workBudget);
      if (solved !== null) return solved;
      if ((P.work ?? 0) > workBudget) return null;
    }
  }
  return null;
}

// ---------------------------------------------------------------------------
// Verification: recompute every clue from a candidate grid and compare.
// ---------------------------------------------------------------------------
function verify(W, H, rowClues, colClues, grid) {
  const check = (cells, clue) => {
    let ci = 0;
    let run = 0;
    for (let i = 0; i <= cells.length; i++) {
      if (i < cells.length && cells[i] === FILLED) { run++; continue; }
      if (run > 0) {
        if (clue[ci] !== run) return false;
        ci++;
        run = 0;
      }
    }
    return ci === clue.length;
  };
  const line = new Int8Array(Math.max(W, H));
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) line[x] = grid[y * W + x];
    if (!check(line.subarray(0, W), rowClues[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) line[y] = grid[y * W + x];
    if (!check(line.subarray(0, H), colClues[x])) return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Per-puzzle strategy: propagate, quick DFS, local search, long DFS.
// ---------------------------------------------------------------------------
function solvePuzzle(W, H, rowClues, colClues, index) {
  const P = {
    W,
    H,
    rowClues,
    colClues,
    rowAuto: rowClues.map(buildAutomaton),
    colAuto: colClues.map(buildAutomaton),
    cache: new Map(),
    nodes: 0,
    budget: 3000,
    exhausted: false,
    lsSteps: 0,
  };
  const grid = new Int8Array(W * H).fill(UNKNOWN);
  if (!propagate(P, grid, null)) return grid; // cannot happen: a solution exists
  let unknowns = 0;
  for (const v of grid) if (v === UNKNOWN) unknowns++;
  if (unknowns === 0) return grid;
  // Quick DFS: finishes the tight puzzles outright.
  let solved = dfs(P, grid);
  if (solved !== null && verify(W, H, rowClues, colClues, solved)) return solved;
  // Probing with consensus, then DFS with probing at every node — the
  // engine for the medium tiers. Budgeted in line solves (work, not time).
  P.work = 0;
  const probeBudget = W * H <= 700 ? 60000 : W * H <= 2500 ? 250000 : 180000;
  solved = dfsProbe(P, Int8Array.from(grid), probeBudget);
  if (solved !== null && verify(W, H, rowClues, colClues, solved)) return solved;
  // Line-sweep descent, then annealing from its best grid: the loose puzzles.
  let bestGrid = null;
  let bestCost = Infinity;
  const sweepRestarts = W * H > 3000 ? 1 : 2;
  const sweepPicks = W * H > 3000 ? 200 : 420;
  for (let restart = 0; restart < sweepRestarts && bestCost > 0; restart++) {
    const r = sweepSearch(P, 0x9e3779b9 + index * 7919 + restart * 104729, sweepPicks, 18);
    if (r.cost < bestCost) { bestCost = r.cost; bestGrid = r.grid; }
    if (bestCost === 0 && verify(W, H, rowClues, colClues, bestGrid)) return bestGrid;
  }
  const annealSteps = W * H > 3000 ? 10000 : 12000 + W * H * 6;
  const annealAttempts = W * H > 3000 ? 1 : 2;
  for (let attempt = 0; attempt < annealAttempts && bestCost > 0 && bestGrid !== null; attempt++) {
    let start = bestGrid;
    if (attempt > 0) {
      // Perturb the best grid (seeded flips) and anneal the copy.
      const rng = mulberry32(0x51ab + index * 131 + attempt * 17);
      start = Int8Array.from(bestGrid);
      const flips = Math.max(4, (W * H * 0.015) | 0);
      for (let f = 0; f < flips; f++) {
        const i = (rng() * W * H) | 0;
        start[i] = start[i] === FILLED ? EMPTY : FILLED;
      }
    }
    const r = anneal(P, start, 0x77c3 + index * 7919 + attempt * 31337, annealSteps);
    if (r.cost < bestCost) { bestCost = r.cost; bestGrid = r.grid; }
    if (bestCost === 0 && verify(W, H, rowClues, colClues, bestGrid)) return bestGrid;
  }
  // Long DFS as a last resort, only where propagation left a small enough
  // residue for search to be plausible (the medium tiers).
  if (unknowns <= 900) {
    P.nodes = 0;
    P.exhausted = false;
    P.budget = 60000;
    solved = dfs(P, grid);
    if (solved !== null && verify(W, H, rowClues, colClues, solved)) return solved;
  }
  return bestGrid !== null ? bestGrid : grid;
}

// ---------------------------------------------------------------------------
// Driver: read every instance, solve, write its grid.
// ---------------------------------------------------------------------------
function parsePuzzle(text) {
  const lines = text.split('\n').map((s) => s.trim()).filter((s) => s.length > 0);
  const [W, H] = lines[0].split(' ').map(Number);
  const clue = (s) => (s === '0' ? [] : s.split(' ').map(Number));
  const rowClues = [];
  const colClues = [];
  for (let y = 0; y < H; y++) rowClues.push(clue(lines[1 + y]));
  for (let x = 0; x < W; x++) colClues.push(clue(lines[1 + H + x]));
  return { W, H, rowClues, colClues };
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
let index = 0;
for (const id of readdirSync(I).sort()) {
  const { W, H, rowClues, colClues } = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  let grid;
  try {
    grid = solvePuzzle(W, H, rowClues, colClues, index);
  } catch {
    grid = new Int8Array(W * H).fill(UNKNOWN);
  }
  index++;
  const rows = [];
  for (let y = 0; y < H; y++) {
    let line = '';
    for (let x = 0; x < W; x++) line += grid[y * W + x] === FILLED ? '#' : '.';
    rows.push(line);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
}
