// Nonogram solver — original implementation written for this competition.
// Approach: exact DP line solver (forward/backward placement tables) driven
// to a fixed point by a propagation queue, probing (trial-and-error on the
// most constrained line's cells), plus depth-first search that branches on
// whole placements of the most constrained line. No clock is ever read and
// no randomness is used: the search budget is counted in units of work
// (line analyses and search nodes), so two executions on the same set are
// byte-identical.
//
// Cell values: 0 = unknown, 1 = filled, 2 = empty.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Work budgets (deterministic counters, never the wall clock).
// One "unit" is a single line analysis. The whole set shares one budget so
// a single pathological puzzle cannot eat the 60 s wall on its own.
const GLOBAL_WORK_BUDGET = 400000;
const PER_PUZZLE_WORK_BUDGET = 120000;
const PER_PUZZLE_NODE_BUDGET = 20000;
const PLACEMENT_COUNT_CAP = 512;
const PLACEMENT_ENUM_CAP = 256;

let workUsed = 0;
let hitBudget = false;

// ---------------------------------------------------------------------------
// Line analysis (scratch buffers are reused across calls; see solvePuzzle).
//
// analyseLine(cells, clues, sc) returns null on contradiction, otherwise
// { canFill, canEmpty } (views into the scratch buffers, valid until the
// next analyseLine call) and the number of consistent placements (capped).
//
// pref[i][j]: the first j blocks fit inside cells[0..i).
// suff[i][j]: blocks j..k-1 fit inside cells[i..n).
// A block ending at cell e needs the cell before it (if any) to be emptyable,
// which the pref recurrence enforces by stepping to i-L-1, not i-L.
// ---------------------------------------------------------------------------
function analyseLine(cells, clues, sc) {
  workUsed++;
  const n = cells.length;
  const k = clues.length;
  const W = k + 1; // stride
  const pref = sc.pref;
  const suff = sc.suff;
  const cnt = sc.cnt;
  const fillPref = sc.fillPref;
  const diff = sc.diff;
  const canFill = sc.canFill;
  const canEmpty = sc.canEmpty;

  for (let i = 0; i < n; i++) {
    fillPref[i + 1] = fillPref[i] + (cells[i] !== EMPTY ? 1 : 0);
  }
  // Minimum cells needed to place the first j blocks (blocks + separators),
  // and the last k-j blocks: used to prune the DP loops to feasible (i, j).
  const minPref = sc.minPref;
  const minSuff = sc.minSuff;
  minPref[0] = 0;
  for (let j = 1; j <= k; j++) minPref[j] = minPref[j - 1] + clues[j - 1] + 1;
  minSuff[k] = 0;
  for (let j = k - 1; j >= 0; j--) minSuff[j] = minSuff[j + 1] + clues[j] + 1;

  // Forward table + placement counts.
  pref[0] = 1;
  cnt[0] = 1;
  for (let j = 1; j <= k; j++) { pref[j] = 0; cnt[j] = 0; }
  for (let i = 1; i <= n; i++) {
    const base = i * W;
    const prev = (i - 1) * W;
    // j blocks need minPref[j] - 1 cells (no trailing separator needed).
    let jMax = 0;
    while (jMax < k && minPref[jMax + 1] - 1 <= i) jMax++;
    for (let j = 0; j <= jMax; j++) {
      let ok = 0;
      let c = 0;
      if (cells[i - 1] !== FILLED && pref[prev + j]) {
        ok = 1;
        c += cnt[prev + j];
      }
      if (j > 0) {
        const L = clues[j - 1];
        if (i >= L && fillPref[i] - fillPref[i - L] === L) {
          if (i - L === 0) {
            if (pref[j - 1]) { ok = 1; c += cnt[j - 1]; }
          } else if (cells[i - L - 1] !== FILLED && pref[(i - L - 1) * W + (j - 1)]) {
            ok = 1;
            c += cnt[(i - L - 1) * W + (j - 1)];
          }
        }
      }
      pref[base + j] = ok;
      cnt[base + j] = c > PLACEMENT_COUNT_CAP ? PLACEMENT_COUNT_CAP : c;
    }
    // Entries past jMax are impossible (not enough cells); zero them so
    // later rows never read a stale value from the reused scratch buffer.
    for (let j = jMax + 1; j <= k; j++) { pref[base + j] = 0; cnt[base + j] = 0; }
  }
  if (!pref[n * W + k]) return null;

  // Backward table.
  for (let j = 0; j <= k; j++) suff[n * W + j] = j === k ? 1 : 0;
  for (let i = n - 1; i >= 0; i--) {
    const base = i * W;
    const next = (i + 1) * W;
    // Blocks j..k-1 need minSuff[j] - 1 cells (no leading separator needed).
    let jMin = k;
    while (jMin > 0 && minSuff[jMin - 1] - 1 <= n - i) jMin--;
    for (let j = k; j >= jMin; j--) {
      let ok = 0;
      if (cells[i] !== FILLED && suff[next + j]) ok = 1;
      if (j < k) {
        const L = clues[j];
        if (i + L <= n && fillPref[i + L] - fillPref[i] === L) {
          if (i + L === n) {
            if (suff[n * W + (j + 1)]) ok = 1;
          } else if (cells[i + L] !== FILLED && suff[(i + L + 1) * W + (j + 1)]) {
            ok = 1;
          }
        }
      }
      suff[base + j] = ok;
    }
    // Entries below jMin are impossible (not enough cells left); zero them
    // so later rows never read a stale value from the reused scratch buffer.
    for (let j = 0; j < jMin; j++) suff[base + j] = 0;
  }

  // canEmpty: some split of the blocks leaves cell p empty. A known cell
  // can only take its own value.
  for (let p = 0; p < n; p++) {
    if (cells[p] === FILLED) { canFill[p] = 1; canEmpty[p] = 0; continue; }
    if (cells[p] === EMPTY) { canFill[p] = 0; canEmpty[p] = 1; continue; }
    canFill[p] = 0;
    canEmpty[p] = 0;
    for (let j = 0; j <= k; j++) {
      if (pref[p * W + j] && suff[(p + 1) * W + j]) { canEmpty[p] = 1; break; }
    }
  }
  // canFill: mark every cell covered by some valid block start, via a
  // difference array (one pass over starts, one prefix sum).
  for (let i = 0; i <= n; i++) diff[i] = 0;
  for (let j = 0; j < k; j++) {
    const L = clues[j];
    for (let s = 0; s + L <= n; s++) {
      if (fillPref[s + L] - fillPref[s] !== L) continue;
      const preOk = s === 0 ? j === 0 : (cells[s - 1] !== FILLED && pref[(s - 1) * W + j]);
      if (!preOk) continue;
      const sufOk = s + L === n ? j + 1 === k : (cells[s + L] !== FILLED && suff[(s + L + 1) * W + (j + 1)]);
      if (!sufOk) continue;
      diff[s]++;
      diff[s + L]--;
    }
  }
  let run = 0;
  for (let p = 0; p < n; p++) {
    run += diff[p];
    if (cells[p] === UNKNOWN && run > 0) canFill[p] = 1;
  }
  return { canFill, canEmpty, placements: cnt[n * W + k] };
}

// Enumerate every placement of a line consistent with its known cells.
// Returns an array of Int8Array line values, or null when the count exceeds
// PLACEMENT_ENUM_CAP (caller then falls back to single-cell branching).
function enumeratePlacements(cells, clues) {
  const n = cells.length;
  const k = clues.length;
  const out = [];
  const cur = new Int8Array(n).fill(EMPTY);
  const need = new Array(k + 1).fill(0);
  for (let j = k - 1; j >= 0; j--) need[j] = need[j + 1] + clues[j] + 1;
  function rec(j, pos) {
    if (out.length >= PLACEMENT_ENUM_CAP) return;
    if (j === k) {
      for (let p = pos; p < n; p++) if (cells[p] === FILLED) return;
      out.push(cur.slice());
      return;
    }
    const L = clues[j];
    const lastStart = n - (need[j] - 1);
    for (let s = pos; s <= lastStart; s++) {
      // Gap cells pos..s-1 must all be emptyable; a filled cell in the gap
      // rules out this start and every later one (the gap only grows).
      let gapOk = true;
      for (let p = pos; p < s; p++) if (cells[p] === FILLED) { gapOk = false; break; }
      if (!gapOk) break;
      // Block cells s..s+L-1 must all be fillable; a later start may work.
      let ok = true;
      for (let p = s; p < s + L; p++) if (cells[p] === EMPTY) { ok = false; break; }
      if (!ok) continue;
      // The separator cell after the block must be emptyable (or end of
      // line); a later start may still cover it with the block.
      if (s + L < n && cells[s + L] === FILLED) continue;
      for (let p = s; p < s + L; p++) cur[p] = FILLED;
      rec(j + 1, s + L + 1);
      for (let p = s; p < s + L; p++) cur[p] = EMPTY;
      if (out.length >= PLACEMENT_ENUM_CAP) return;
    }
  }
  rec(0, 0);
  return out.length >= PLACEMENT_ENUM_CAP ? null : out;
}

// ---------------------------------------------------------------------------
// Puzzle solving
// ---------------------------------------------------------------------------

function solvePuzzle(width, height, rows, cols) {
  const N = width * height;
  let grid = new Int8Array(N); // all UNKNOWN
  const lineCount = height + width;
  const lineCells = new Array(lineCount);
  const lineClues = new Array(lineCount);
  for (let y = 0; y < height; y++) {
    const arr = new Array(width);
    for (let x = 0; x < width; x++) arr[x] = y * width + x;
    lineCells[y] = arr;
    lineClues[y] = rows[y];
  }
  for (let x = 0; x < width; x++) {
    const arr = new Array(height);
    for (let y = 0; y < height; y++) arr[y] = y * width + x;
    lineCells[height + x] = arr;
    lineClues[height + x] = cols[x];
  }

  // Scratch buffers, sized for the longest line and the most blocks.
  let maxN = 0;
  let maxK = 0;
  for (let l = 0; l < lineCount; l++) {
    if (lineCells[l].length > maxN) maxN = lineCells[l].length;
    if (lineClues[l].length > maxK) maxK = lineClues[l].length;
  }
  const sc = {
    pref: new Uint8Array((maxN + 1) * (maxK + 1)),
    suff: new Uint8Array((maxN + 1) * (maxK + 1)),
    cnt: new Uint32Array((maxN + 1) * (maxK + 1)),
    fillPref: new Uint16Array(maxN + 1),
    diff: new Int16Array(maxN + 1),
    minPref: new Uint16Array(maxK + 1),
    minSuff: new Uint16Array(maxK + 1),
    canFill: new Uint8Array(maxN),
    canEmpty: new Uint8Array(maxN),
  };
  // Per-line working cell buffer (reused; analyseLine's results are
  // consumed before any call that would overwrite it).
  const cellsBuf = new Int8Array(maxN);

  let nodes = 0;
  const puzzleWorkStart = workUsed;
  let puzzleBudgetHit = false;
  const queue = [];
  const inQueue = new Uint8Array(lineCount);
  let queueHead = 0;

  function enqueue(line) {
    if (!inQueue[line]) {
      inQueue[line] = 1;
      queue.push(line);
    }
  }
  function touchCell(g) {
    enqueue(Math.floor(g / width));
    enqueue(height + (g % width));
  }
  function seedAll() {
    queue.length = 0;
    queueHead = 0;
    inQueue.fill(0);
    for (let l = 0; l < lineCount; l++) enqueue(l);
  }

  // Drain the queue to a fixed point. Returns false on contradiction (or
  // when a work budget ran out, flagged via hitBudget/puzzleBudgetHit).
  function propagate() {
    while (queueHead < queue.length) {
      const line = queue[queueHead++];
      inQueue[line] = 0;
      const idxs = lineCells[line];
      const n = idxs.length;
      for (let i = 0; i < n; i++) cellsBuf[i] = grid[idxs[i]];
      const cells = cellsBuf.subarray(0, n);
      const res = analyseLine(cells, lineClues[line], sc);
      if (res === null) return false;
      if (workUsed > GLOBAL_WORK_BUDGET) { hitBudget = true; return false; }
      if (workUsed - puzzleWorkStart > PER_PUZZLE_WORK_BUDGET) { puzzleBudgetHit = true; return false; }
      for (let i = 0; i < n; i++) {
        const g = idxs[i];
        if (grid[g] !== UNKNOWN) continue;
        if (!res.canFill[i] && !res.canEmpty[i]) return false;
        if (!res.canFill[i]) {
          grid[g] = EMPTY;
          touchCell(g);
        } else if (!res.canEmpty[i]) {
          grid[g] = FILLED;
          touchCell(g);
        }
      }
    }
    queue.length = 0;
    queueHead = 0;
    return true;
  }

  function isSolved() {
    for (let i = 0; i < N; i++) if (grid[i] === UNKNOWN) return false;
    return true;
  }

  // Trial: set cell g to value on a scratch copy and propagate.
  // Returns 'solved' (grid then holds the trial's solution), 'contradiction',
  // 'stuck', or 'budget' when a work/node budget ran out.
  function trial(g, value) {
    nodes++;
    if (nodes > PER_PUZZLE_NODE_BUDGET || workUsed > GLOBAL_WORK_BUDGET ||
        workUsed - puzzleWorkStart > PER_PUZZLE_WORK_BUDGET) return 'budget';
    const savedGrid = grid;
    const trialGrid = grid.slice();
    trialGrid[g] = value;
    grid = trialGrid;
    queue.length = 0;
    queueHead = 0;
    inQueue.fill(0);
    touchCell(g);
    const ok = propagate();
    if (!ok) {
      grid = savedGrid;
      queue.length = 0;
      queueHead = 0;
      inQueue.fill(0);
      return (hitBudget || puzzleBudgetHit) ? 'budget' : 'contradiction';
    }
    if (isSolved()) {
      queue.length = 0;
      queueHead = 0;
      inQueue.fill(0);
      return 'solved';
    }
    grid = savedGrid;
    queue.length = 0;
    queueHead = 0;
    inQueue.fill(0);
    return 'stuck';
  }

  // Depth-first search. Invariant at entry: the queue holds exactly the
  // lines that still need propagation (seeded by the caller). Returns true
  // when grid holds a solution, false on proven contradiction, null when a
  // budget ran out.
  function search() {
    nodes++;
    if (nodes > PER_PUZZLE_NODE_BUDGET || workUsed > GLOBAL_WORK_BUDGET ||
        workUsed - puzzleWorkStart > PER_PUZZLE_WORK_BUDGET) return null;
    if (!propagate()) return (hitBudget || puzzleBudgetHit) ? null : false;
    if (isSolved()) return true;

    // Branch line: the one with the fewest unknown cells (> 0). Counting
    // unknowns is a plain grid scan — no DP per line per node.
    function pickBranchLine() {
      let bestLine = -1;
      let bestUnknown = Infinity;
      for (let l = 0; l < lineCount; l++) {
        const idxs = lineCells[l];
        let unknown = 0;
        for (let i = 0; i < idxs.length; i++) if (grid[idxs[i]] === UNKNOWN) unknown++;
        if (unknown > 0 && unknown < bestUnknown) {
          bestUnknown = unknown;
          bestLine = l;
          if (unknown === 1) break;
        }
      }
      return { line: bestLine, unknown: bestUnknown };
    }

    // Probing: try each unknown cell of the most constrained line both
    // ways; a contradiction on one side forces the other value. Repeat
    // while a probe forces a cell.
    for (;;) {
      const { line: pl, unknown: pu } = pickBranchLine();
      if (pl < 0) return false;
      const pidxs = lineCells[pl];
      const unknowns = [];
      for (let i = 0; i < pidxs.length; i++) if (grid[pidxs[i]] === UNKNOWN) unknowns.push(pidxs[i]);
      // Probe every unknown cell of a narrow line; on a wide-open line only
      // a sample (a full probe there costs more than it can save).
      const probeCells = pu <= 40 ? unknowns : unknowns.slice(0, 12);
      let forced = false;
      for (const g of probeCells) {
        const r1 = trial(g, FILLED);
        if (r1 === 'solved') return true;
        if (r1 === 'budget') return null;
        if (r1 === 'contradiction') {
          grid[g] = EMPTY;
          queue.length = 0;
          queueHead = 0;
          inQueue.fill(0);
          touchCell(g);
          if (!propagate()) return (hitBudget || puzzleBudgetHit) ? null : false;
          if (isSolved()) return true;
          forced = true;
          break;
        }
        const r2 = trial(g, EMPTY);
        if (r2 === 'solved') return true;
        if (r2 === 'budget') return null;
        if (r2 === 'contradiction') {
          grid[g] = FILLED;
          queue.length = 0;
          queueHead = 0;
          inQueue.fill(0);
          touchCell(g);
          if (!propagate()) return (hitBudget || puzzleBudgetHit) ? null : false;
          if (isSolved()) return true;
          forced = true;
          break;
        }
      }
      if (!forced) break;
    }

    const { line: bestLine } = pickBranchLine();
    if (bestLine < 0) return false;

    const idxs = lineCells[bestLine];
    const n = idxs.length;
    for (let i = 0; i < n; i++) cellsBuf[i] = grid[idxs[i]];
    const cells = cellsBuf.subarray(0, n);
    const res = analyseLine(cells, lineClues[bestLine], sc);
    if (res === null) return false;
    if (workUsed > GLOBAL_WORK_BUDGET) return null;
    // NOTE: res.canFill/canEmpty are scratch views; enumeratePlacements
    // does not call analyseLine, so the placement arrays below are safe.
    const saved = grid.slice();

    if (res.placements <= PLACEMENT_ENUM_CAP) {
      const placements = enumeratePlacements(cells, lineClues[bestLine]);
      if (placements !== null && placements.length > 0) {
        for (const pl of placements) {
          grid.set(saved);
          queue.length = 0;
          queueHead = 0;
          inQueue.fill(0);
          for (let i = 0; i < n; i++) {
            if (grid[idxs[i]] !== pl[i]) {
              grid[idxs[i]] = pl[i];
              touchCell(idxs[i]);
            }
          }
          const r = search();
          if (r === true) return true;
          if (r === null) return null;
        }
        grid.set(saved);
        return false;
      }
    }
    // Fallback: branch on a single unknown cell of that line (filled first).
    let cellIdx = -1;
    for (let i = 0; i < n; i++) {
      if (grid[idxs[i]] === UNKNOWN) { cellIdx = idxs[i]; break; }
    }
    if (cellIdx < 0) return false;
    for (const value of [FILLED, EMPTY]) {
      grid.set(saved);
      queue.length = 0;
      queueHead = 0;
      inQueue.fill(0);
      grid[cellIdx] = value;
      touchCell(cellIdx);
      const r = search();
      if (r === true) return true;
      if (r === null) return null;
    }
    grid.set(saved);
    return false;
  }

  seedAll();
  const solved = search() === true;
  return { grid, solved };
}

// ---------------------------------------------------------------------------
// Driver: one run answers every puzzle under /input, writes /output.
// ---------------------------------------------------------------------------

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (l) => {
    const t = l.trim();
    return t === '' || t === '0' ? [] : t.split(/\s+/).map(Number);
  };
  const rows = [];
  const cols = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y] ?? '0'));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x] ?? '0'));
  return { width, height, rows, cols };
}

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const ids = readdirSync(INPUT).sort();
for (const id of ids) {
  const { width, height, rows, cols } = parsePuzzle(
    readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8'),
  );
  const { grid } = solvePuzzle(width, height, rows, cols);
  const outLines = [];
  for (let y = 0; y < height; y++) {
    let row = '';
    for (let x = 0; x < width; x++) row += grid[y * width + x] === FILLED ? '#' : '.';
    outLines.push(row);
  }
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'solution.txt'), outLines.join('\n') + '\n');
}
