/* What the block, the last line, the defensive lines and the passes that break them share: numpy's
   and Python's rounding, the hull as scipy's Qhull gives it, the provider's lines refilled by depth
   (trackviz.recompute.defensive_lines) and the written rule of a line break
   (recompute.line_crossing, line_break; trackviz.block.crossing, _end_passed). */

// np.rint and f"{v:.0f}": a tie to the even neighbour, and "-0" for a negative that rounds to zero
const rintEven = (v) => (Math.abs(v % 1) === 0.5 ? 2 * Math.round(v / 2) : Math.round(v));
const fmt0 = (v) => { const r = rintEven(v); return r === 0 && (v < 0 || Object.is(v, -0)) ? "-0" : String(r); };
const otherSide = (side) => (side === "home" ? "away" : "home");

/* The convex hull of `pts` counter-clockwise with no point on an edge or twice, as Qhull's vertices
   come (Andrew's monotone chain); the vertex it starts on is not Qhull's, which no rule gives. */
function convexHull(pts) {
  const p = [...new Map(pts.map((q) => [`${q[0]},${q[1]}`, q])).values()].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const half = (list) => list.reduce((h, q) => { while (h.length >= 2 && cross(h.at(-2), h.at(-1), q) <= 0) h.pop(); h.push(q); return h; }, []);
  const lower = half(p), upper = half([...p].reverse());
  return [...lower.slice(0, -1), ...upper.slice(0, -1)];
}

// a stable sort of indices by a key, as np.argsort(kind="stable")
const stableBy = (idx, key) => idx.map((i, k) => [key(i), k, i]).sort((a, b) => a[0] - b[0] || a[1] - b[1]).map((r) => r[2]);

/* The provider's lines of the player possession under way, refilled by depth from where the
   outfield defenders stand (block.structure, recompute.defensive_lines): the team attacking, the
   sign that turns the pitch so it attacks +x, and each line by name, last, second_last and first,
   its players' slots across the pitch; null with no organised defence or a structure that does not
   fit the defenders on the frame. */
function structureLines(frame, names) {
  const held = frame.held;
  if (!held || held.organised !== true || Number.isNaN(held.structure)) return null;
  const att = held.side, sg = held.attacks;
  const outfield = frame.rows.filter((n) => frame.side[n] !== att && !frame.keeper[n]);
  const sizes = String(Math.trunc(held.structure)).split("").map(Number);
  if (sizes.reduce((a, b) => a + b, 0) !== outfield.length) return null;
  const deep = stableBy(outfield, (n) => -(sg * frame.xy[n][0]));
  const rows = [];
  let at = 0;
  for (const size of sizes) { const row = deep.slice(at, at + size); at += size; if (row.length >= 2) rows.push(row); }
  const named = [["last", rows[0]], ["second_last", rows[1]], ...(rows.length >= 3 ? [["first", rows.at(-1)]] : [])]
    .filter(([name, row]) => row && names.includes(name))
    .map(([name, row]) => [name, stableBy(row, (n) => sg * frame.xy[n][1])]);
  return named.length ? { att, side: otherSide(att), sg, lines: named } : null;
}

// np.interp at v of the curve (ly, lx), ly ascending: flat past either end
function interp(v, ly, lx) {
  const n = ly.length;
  if (v < ly[0]) return lx[0];
  if (v > ly[n - 1]) return lx[n - 1];
  let j = 0;
  while (j + 1 < n && ly[j + 1] <= v) j++;
  if (j === n - 1 || v === ly[j]) return lx[j];
  return (lx[j + 1] - lx[j]) / (ly[j + 1] - ly[j]) * (v - ly[j]) + lx[j];
}

/* recompute.line_break: "through", "around" or null for a pass from a to b over the line `pts`, all
   in the frame where the team on the ball attacks +x; an around break forward within `forward`
   degrees, a through break between players `gap` metres apart at the most. */
function lineBreak(pts, a, b, forward, gap) {
  const line = stableBy(pts.map((_, k) => k), (k) => pts[k][1]).map((k) => pts[k]);
  const ly = line.map((q) => q[1]), lx = line.map((q) => q[0]);
  const past = (q) => q[0] > interp(q[1], ly, lx);
  if (past(a) || !past(b)) return null;
  const d = [b[0] - a[0], b[1] - a[1]];
  const corners = d[1] ? ly.map((y) => (y - a[1]) / d[1]).filter((c) => c > 0 && c < 1) : [];
  const ts = [...new Set([0, 1, ...corners])].sort((u, w) => u - w);
  const p = ts.map((u) => [a[0] + u * d[0], a[1] + u * d[1]]), dx = p.map((q) => q[0] - interp(q[1], ly, lx));
  const k = dx.findIndex((g, m) => m + 1 < dx.length && g <= 0 && dx[m + 1] > 0);
  const y = k < 0 ? null : p[k][1] + dx[k] / (dx[k] - dx[k + 1]) * (p[k + 1][1] - p[k][1]);
  if (y === null || !(ly[0] <= y && y <= ly.at(-1))) return Math.abs(Math.atan2(d[1], d[0]) * (180 / Math.PI)) <= forward ? "around" : null;
  let m = 0;
  while (m < ly.length && ly[m] <= y) m++;
  m = Math.min(m, ly.length - 1);
  return Math.hypot(line[m][0] - line[m - 1][0], line[m][1] - line[m - 1][1]) <= gap ? "through" : null;
}

/* block.crossing: where the path a to b first crosses the line `pts` held flat past its end players
   out to `reach` metres across, in pitch coordinates; null where it does not. */
function crossingOf(pts, a, b, reach) {
  const p = stableBy(pts.map((_, k) => k), (k) => pts[k][1]).map((k) => pts[k]);
  const ext = [[p[0][0], -reach], ...p, [p.at(-1)[0], reach]], d = [b[0] - a[0], b[1] - a[1]];
  let first = null;
  for (let k = 0; k + 1 < ext.length; k++) {
    const c = ext[k], e = [ext[k + 1][0] - c[0], ext[k + 1][1] - c[1]], den = d[0] * e[1] - d[1] * e[0];
    if (Math.abs(den) < 1e-12) continue;           // block.crossing's own, block.py:361
    const s = ((c[0] - a[0]) * e[1] - (c[1] - a[1]) * e[0]) / den, u = ((c[0] - a[0]) * d[1] - (c[1] - a[1]) * d[0]) / den;
    if (s >= 0 && s <= 1 && u >= 0 && u <= 1 && (first === null || s < first)) first = s;
  }
  return first === null ? null : [a[0] + first * d[0], a[1] + first * d[1]];
}

// block._end_passed: the end player a crossing lies past, along the line held flat, or null between
function endPassed(pts, hit) {
  const p = stableBy(pts.map((_, k) => k), (k) => pts[k][1]).map((k) => pts[k]);
  return hit[1] < p[0][1] ? p[0] : hit[1] > p.at(-1)[1] ? p.at(-1) : null;
}
