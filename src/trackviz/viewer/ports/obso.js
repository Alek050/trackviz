/* trackviz.obso (Spearman 2018, Eq. 2) on a frame with players moved: S · C · T over pitch control's
   grid for the layer's team, or the one in possession in the phase under way, as
   trackviz.obso.opportunity computes it.

   C  home control (_databallpy.js) without the attackers in an offside position, read live as
      trackviz.offside.positions reads them on the tracked points and the tracking's ball, the
      player on the ball apart; 1.0 minus it for the away team
   T  a normal round the tracking's ball, sigma metres wide, times C ** alpha, over its sum as numpy
      takes it, so the field sums to 1
   S  the package's location xG (trackviz.xg.value) at each cell turned into the attack's frame,
      worked out once per side of attack; BLAS fuses the logit's two products into one rounding,
      which the port does not repeat, so the logit comes out a last bit apart on part of the cells

   vmax is trackviz.accessible_space.top: the 99th percentile of the values above 0 by numpy's linear
   method, None where none is. While the ball is out of play, or for a layer with no xG, the Surface
   is all zeros with no top. */
PORTS.obso = (() => {
  const scores = new Map();
  const hypot = (a, b) => Math.sqrt(a * a + b * b);

  /* numpy's sum of a float64 array: its iterator's buffers of `block` cells (np.getbufsize) added in
     turn, each by pairwise summation (umath loops_utils.h.src), eight running sums in blocks of up to
     128 and halves above. */
  const sum = (a, block) => {
    let total = 0;
    for (let lo = 0; lo < a.length; lo += block) total += pairwiseSum(a, lo, Math.min(block, a.length - lo));
    return total;
  };
  const pairwiseSum = (a, lo, n) => {
    if (n < 8) {
      let s = 0;
      for (let i = lo; i < lo + n; i++) s += a[i];
      return s;
    }
    if (n <= 128) {
      const r = a.slice(lo, lo + 8);
      let i = 8;
      for (; i < n - (n % 8); i += 8) for (let j = 0; j < 8; j++) r[j] += a[lo + i + j];
      let s = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
      for (; i < n; i++) s += a[lo + i];
      return s;
    }
    const half = Math.floor(n / 2) - (Math.floor(n / 2) % 8);
    return pairwiseSum(a, lo, half) + pairwiseSum(a, lo + half, n - half);
  };

  /* Who of `side` stands offside: past the furthest along the attack of the second-last opponent,
     the ball's leading part and the halfway line, by more than `level`; no one where the opponents
     are fewer than two. `s` is +1 when the attack runs towards +x. */
  const offside = (frame, side, s, { ball_radius, level }) => {
    const along = frame.xy.map(([x]) => (s > 0 ? x : -x)), attacking = frame.side.map((t) => t === side);
    const deep = along.filter((a, n) => !attacking[n] && !Number.isNaN(a)).sort((a, b) => b - a);
    const line = Math.max(deep.length > 1 ? deep[1] : NaN, s * frame.ball[0] + ball_radius, 0);
    return along.map((a, n) => attacking[n] && n !== frame.carrier && a > line + level);
  };

  /* S at each cell (trackviz.xg.features, value), the goal line at x = goal in the attack's frame. */
  const scoring = (given, sign, goal) => {
    const key = `${sign},${goal},${given.xg},${given.post_y},${DATABALLPY.gridKey(given)}`;
    if (!scores.has(key)) {
      const [c0, c1, c2] = given.xg, p = given.post_y, s = new Float64Array(given.x.length * given.y.length);
      let k = 0;
      for (const gy of given.y) for (const gx of given.x) {
        const x = gx * sign, y = gy * sign, ax = goal - x, ay = p - y, by = -p - y;
        const dist = hypot(x - goal, y - Math.min(Math.max(y, -p), p)), norm = hypot(ax, ay) * hypot(ax, by);
        const angle = Math.abs(Math.acos(Math.min(Math.max(norm > 0 ? (ax * ax + ay * by) / norm : 0, -1), 1)));
        s[k++] = 1 / (1 + Math.exp(-(c0 + (dist * c1 + angle * c2))));
      }
      scores.set(key, s);
    }
    return scores.get(key);
  };

  const top = (o, percentile) => {
    const v = o.filter((x) => Number.isFinite(x) && x > 0).sort(), n = v.length;
    if (!n) return null;
    const at = (n - 1) * (percentile / 100), i = Math.floor(at), w = at - i;
    if (at >= n - 1) return v[n - 1];
    const step = v[i + 1] - v[i];
    return w >= 0.5 ? v[i + 1] - step * (1 - w) : v[i] + step * w;
  };

  return (frame, given) => {
    const side = given.team ?? frame.possession, { x, y } = given, n = x.length * y.length;
    const surface = (values, vmax) => [{ type: "Surface", heading: "", style: "obso", x, y, vmax, values, size: null, shade: null }];
    if (!given.xg || side == null) return surface(new Array(n).fill(0), null);
    const sign = (side === "home") === (frame.home_attacks > 0) ? 1 : -1;
    const out = given.offside ? offside(frame, side, sign, given) : [];
    const home = DATABALLPY.homeControl(frame, given, (k) => !out[k]);
    const control = side === "home" ? home : home.map((h) => 1 - h);
    const [bx, by] = frame.ball, spread = 2 * (given.sigma * given.sigma), t = new Float64Array(n);
    for (let j = 0, k = 0; j < y.length; j++) {
      for (let i = 0; i < x.length; i++, k++) {
        const dx = x[i] - bx, dy = y[j] - by;
        t[k] = Math.exp(-(dx * dx + dy * dy) / spread) * Math.pow(control[k], given.alpha);
      }
    }
    const total = sum(t, given.sum_block), s = scoring(given, sign, frame.length / 2);
    const o = t.map((v, k) => s[k] * control[k] * (total > 0 ? v / total : 0));
    return surface(Array.from(o), top(o, given.top));
  };
})();
