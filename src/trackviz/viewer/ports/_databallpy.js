/* databallpy 0.8.1's pitch control (databallpy/features/pitch_control.py), which trackviz.pitch_control
   calls as it is, written once for the ports of pitch_control and obso. A player's influence is a
   normal over the grid centred half a second ahead of him (:163), spread by his speed and his
   distance to the ball (:55, :85-93), turned with his velocity (:123-134) and normalised by its own
   maximum (:216); a player whose model velocity has no vx is left out (:240). A team's influence is
   the sum of its players' in the cache's row order (:261, frame.rows), and the library returns the
   sigmoid of away minus home (:318), so home control is 1.0 minus it (trackviz/pitch_control.py:75).

   `given` holds the layer's grid (x and y, cell centres in metres, ascending), `causal`, and the
   limits that are keyword defaults of the library's functions (min_r, max_r in metres, max_speed in
   m/s), all from ports/pitch_control.py. The float forms are numpy's wherever JavaScript has them:
   np.power(x, 2) is x * x, d ** 3 is libm's pow, np.linalg.norm of two numbers is the square root of
   their sum of squares, and that form stands in for np.hypot too, being glibc's to the bit more often
   than Math.hypot. What stays apart, in the last bit or two: V8's exp, atan2, cos, sin and pow against
   glibc's, and the covariance's BLAS products and LAPACK inverse, which fuse and divide where the
   closed form below does not.

   A player's influence depends on nothing but his position, his velocity, the ball and the grid, so
   it is kept by slot and worked out again only when one of them changes: a drag recomputes the
   player dragged, and obso reads the arrays pitch control left. */
const DATABALLPY = (() => {
  const CUBE_M3 = 972, SPREAD_FLOOR_M = 0.001, AHEAD_S = 0.5;   // pitch_control.py:55, :91, :163, in the function bodies
  const kept = [];

  const gridKey = ({ x, y }) => `${x[0]},${x.at(-1)},${x.length},${y[0]},${y.at(-1)},${y.length}`;

  const ball = (frame) => {
    if (Number.isNaN(frame.ball[0]) || Number.isNaN(frame.ball[1])) throw new Error("pitch control needs the ball's position at the frame");
    return frame.ball;
  };

  /* One player's influence, (ny * nx) row-major: exp(E - max E) with E the normal's exponent. The
     covariance is Rot S S Rot^T with each product rounded as numpy's chain rounds it; Rot^T stands
     for np.linalg.inv(Rot). Math.max keeps a NaN, as numpy's max does. */
  const influence = (px, py, vx, vy, d, { x, y, min_r, max_r, max_speed }) => {
    const r = Math.min(min_r + Math.pow(d, 3) / CUBE_M3, max_r);
    const speed = Math.min(Math.sqrt(vx * vx + vy * vy), max_speed), ratio = (speed * speed) / (max_speed * max_speed);
    const s1 = r + r * ratio, s2 = Math.max(r - r * ratio, SPREAD_FLOOR_M);
    const turn = Math.atan2(vy, vx), c = Math.cos(turn), s = Math.sin(turn);
    const a = c * s1 * s1, b = -s * s2 * s2, e = s * s1 * s1, f = c * s2 * s2;
    const vxx = a * c + b * -s, cxy = a * s + b * c, cyx = e * c + f * -s, vyy = e * s + f * c, det = vxx * vyy - cxy * cyx;
    const mx = px + AHEAD_S * vx, my = py + AHEAD_S * vy, out = new Float64Array(x.length * y.length);
    let top = -Infinity;
    for (let j = 0, k = 0; j < y.length; j++) {
      const dy = y[j] - my;
      for (let i = 0; i < x.length; i++, k++) {
        const dx = x[i] - mx;
        out[k] = (-0.5 * (dx * (vyy * dx - cxy * dy) + dy * (vxx * dy - cyx * dx))) / det;
        top = Math.max(top, out[k]);
      }
    }
    for (let k = 0; k < out.length; k++) out[k] = Math.exp(out[k] - top);
    return out;
  };

  /* Each slot's influence, null for a player left out; the arrays are shared and never written. */
  const influences = (frame, given) => {
    const [bx, by] = ball(frame), grid = gridKey(given);
    return frame.xy.map(([px, py], k) => {
      const [vx, vy] = given.causal ? modelVelocity(frame, k) : frame.v[k];
      if (Number.isNaN(vx)) return null;
      const key = `${px},${py},${vx},${vy},${bx},${by},${grid}`;
      if (kept[k]?.key !== key) {
        const dx = px - bx, dy = py - by;
        kept[k] = { key, values: influence(px, py, vx, vy, Math.sqrt(dx * dx + dy * dy), given) };
      }
      return kept[k].values;
    });
  };

  const homeControl = (frame, given, keep = () => true) => {
    const all = influences(frame, given), n = given.x.length * given.y.length;
    const home = new Float64Array(n), away = new Float64Array(n);
    for (const k of frame.rows) {
      if (!all[k] || !keep(k)) continue;
      const sum = frame.side[k] === "home" ? home : away;
      for (let c = 0; c < n; c++) sum[c] += all[k][c];
    }
    return home.map((h, c) => 1 - 1 / (1 + Math.exp(-(away[c] - h))));
  };

  return { gridKey, homeControl };
})();
