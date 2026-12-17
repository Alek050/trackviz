/* How well the passer sees each passing option, trackviz.player_view.OptionsInView on a moved frame:
   Arbués-Sangüesa et al. 2020's Formula 10 on Bekkers 2026's vision field (trackviz.vision.Vision.at),
   the mean of the passer's field, with what the others hide, over a disc round each receiver joined
   to a tube from the passer (player_view.region). One PerPlayer, a value in [0, 1] per receiver.

   It reads where everyone stands (metres from the centre spot), the passer's model velocity, the
   tracking ball, the live options, the rows' order, and from options_in_view.py the passer, his head
   as the pose measures it, and each player's shoulders from the pose and direction of travel. A
   player with neither faces the tracking ball from where he stands, as from_run turns him on a moved
   frame. No passer, or a head the pose does not measure where the layer does not estimate one, is an
   empty Marks, as the layer returns.

   numpy's bits are kept wherever a lattice point can sit on an edge, so it falls on the same side:
   the distances are glibc's hypot, which neither Math.hypot nor a plain square root gives; the
   projection on the pass is OpenBLAS's matmul, fma(qx, dx, qy * dy); the lattice is np.arange's fill;
   the mean is np.mean's pairwise sum over the buffers of its iterator (np.getbufsize). */
{
  const SPLIT = 2 ** 27 + 1;
  const fma = (a, b, c) => {
    const p = a * b, ca = SPLIT * a, ah = ca - (ca - a), al = a - ah, cb = SPLIT * b, bh = cb - (cb - b), bl = b - bh;
    const e = ah * bh - p + ah * bl + al * bh + al * bl, s = p + c, z = s - p;
    return s + (p - (s - z) + (c - z) + e);
  };
  /* glibc 2.39's hypot, np.hypot here: sysdeps/ieee754/dbl-64/e_hypot.c, Borges 2019's correction in
     its form without FMA, for metres on a pitch, so neither of its rescalings for huge or tiny sides */
  const hypot = (x, y) => {
    const ax = Math.max(Math.abs(x), Math.abs(y)), ay = Math.min(Math.abs(x), Math.abs(y));
    if (ay <= ax * 2 ** -54) return ax + ay;
    const h = Math.sqrt(ax * ax + ay * ay);
    let t1, t2;
    if (h <= 2 * ay) {
      const d = h - ay;
      t1 = ax * (2 * d - ax);
      t2 = (d - 2 * (ax - ay)) * d;
    } else {
      const d = h - ax;
      t1 = 2 * d * (ax - 2 * ay);
      t2 = (4 * d - ay) * ay + d * d;
    }
    return h - (t1 + t2) / (2 * h);
  };
  /* np.arange's fill, start, start + step, then start + i * their difference; and
     numpy/_core/src/umath/loops_utils.h.src's pairwise_sum (PW_BLOCKSIZE 128) over the buffers of
     `block` cells np.mean's iterator hands it */
  const lattice = (lo, hi, step) => {
    const n = Math.max(Math.ceil((hi + step / 2 - lo) / step), 0), delta = lo + step - lo;
    return Array.from({ length: n }, (_, i) => (i === 0 ? lo : i === 1 ? lo + step : lo + i * delta));
  };
  const pairwise = (a, lo, n) => {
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
    return pairwise(a, lo, half) + pairwise(a, lo + half, n - half);
  };
  const mean = (a, block) => {
    let s = 0;
    for (let i = 0; i < a.length; i += block) s += pairwise(a, i, Math.min(block, a.length - i));
    return s / a.length;
  };
  const wrap = (a) => Math.atan2(Math.sin(a), Math.cos(a));
  const angle = (p, q) => Math.acos(Math.min(Math.max((p[0] * q[0] + p[1] * q[1])
    / (Math.sqrt(p[0] * p[0] + p[1] * p[1]) * Math.sqrt(q[0] * q[0] + q[1] * q[1]) + 1e-10), -1), 1));

  PORTS.options_in_view = (frame, given) => {
    const { passer, head: measured, shoulder, travel } = frame.extra.options_in_view;
    const seen = Number.isFinite(measured);
    if (passer === null || !(seen || given.estimated)) return [{ type: "Marks", heading: "", style: "vision", marks: [] }];
    const xy = frame.xy, [ballX, ballY] = frame.ball, V = given.vision, [x0, y0] = xy[passer];
    const run = (k) => (Number.isNaN(travel[k]) ? Math.atan2(ballY - xy[k][1], ballX - xy[k][0]) : travel[k]);
    const head = seen ? measured : run(passer);
    const [vx, vy] = given.causal ? modelVelocity(frame, passer) : frame.v[passer];
    const norm = hypot(vx, vy), speed = Number.isNaN(norm) ? 0 : norm;
    const cr = Math.min(V.radial[0] * speed + V.radial[1], V.radial[2]);
    const ca = Math.min(V.angular[0] * speed + V.angular[1], V.angular[2]);
    const hw = V.width / 2, hd = V.depth / 2;

    /* Each other player's shadow in the rows' order, the order np.prod multiplies them in: the bearing
       of his centre, Formula 6's c_s from his torso's apparent width (Formula 15), and how near the
       passer his centre or a shoulder comes, past which he hides (vision.py:143-178, 1e-10 at :157 and
       :169). Where every shadow is finite, a point outside the wedge is 0 and a shadow the point is not
       behind, or whose profile there is under e^-40, multiplies it by 1 - x with x under 2^-54, which
       is 1 in double: skipped, the same bits. A NaN shadow is carried everywhere, as numpy carries it. */
    const shadow = (k) => {
      const [ox, oy] = xy[k], rx = ox - x0, ry = oy - y0, f = Number.isNaN(shoulder[k]) ? run(k) : shoulder[k];
      const c = Math.cos(f), s = Math.sin(f), d = hypot(rx, ry);
      const v = [[hd, hw], [-hd, hw], [-hd, -hw], [hd, -hw]].map(([lx, ly]) => [c * lx - s * ly + rx, s * lx + c * ly + ry]);
      const edge = (side) => hypot(ox + hw * Math.cos(f + side) - x0, oy + hw * Math.sin(f + side) - y0);
      return { bearing: Math.atan2(ry, rx), cs: d / (Math.max(angle(v[0], v[2]), angle(v[1], v[3])) + 1e-10),
        near: Math.min(d, Math.min(edge(Math.PI / 2), edge(-Math.PI / 2))) };
    };
    const others = given.occlusion ? frame.rows.filter((k) => k !== passer).map(shadow) : [];
    const finite = others.every((o) => Number.isFinite(o.bearing + o.cs + o.near));
    const at = (qx, qy) => {
      const dist = hypot(qx, qy), bearing = Math.atan2(qy, qx), theta = wrap(bearing - head);
      if (finite && Math.abs(theta) > V.half_angle) return 0;
      const t = dist / V.sigma_r, a = theta / V.sigma_a;
      const fov = Math.exp(-cr * (t * t)) * Math.exp(-ca * (a * a)) * (Math.abs(theta) <= V.half_angle ? 1 : 0);
      let left = 1;
      for (const o of others) {
        if (finite) {
          if (!(dist > o.near)) continue;
          const off = bearing - o.bearing, u = (off > Math.PI ? off - 2 * Math.PI : off < -Math.PI ? off + 2 * Math.PI : off) / V.sigma_occ;
          if (o.cs * (u * u) > 40) continue;
        }
        const w = wrap(bearing - o.bearing) / V.sigma_occ;
        left *= 1 - Math.exp(-o.cs * (w * w)) * (dist > o.near ? 1 : 0) * V.alpha;
      }
      return fov * left;
    };

    /* Each receiver's region (player_view.region, 1e-12 at :273), walked y outer and x inner, the order
       np.meshgrid ravels it in and np.mean sums it in. */
    const halfL = frame.length / 2, halfW = frame.width / 2, step = given.step;
    const receivers = [...new Set(frame.options.filter((o) => o[1] === passer).map((o) => o[0]))];
    const values = receivers.map((r) => {
      const [bx, by] = xy[r], dx = bx - x0, dy = by - y0, dd = Math.max(dx * dx + dy * dy, 1e-12);
      const xs = lattice(Math.min(x0, bx) - given.disc, Math.max(x0, bx) + given.disc, step);
      const ys = lattice(Math.min(y0, by) - given.disc, Math.max(y0, by) + given.disc, step);
      const tube = (qx, qy) => {
        const along = fma(qx, dx, qy * dy) / dd;
        return along >= 0 && along <= 1 && hypot(qx - along * dx, qy - along * dy) <= given.tube / 2;
      };
      const seenAt = [];
      for (const py of ys) for (const px of xs) {
        const onPitch = Math.abs(px) <= halfL && Math.abs(py) <= halfW;
        if (onPitch && (hypot(px - bx, py - by) <= given.disc || tube(px - x0, py - y0))) seenAt.push(at(px - x0, py - y0));
      }
      return [r, seenAt.length ? mean(seenAt, given.sum_block) : 0];
    });
    // player_view.py:370-374; NaN values left out, as the page packs a PerPlayer
    return [{ type: "PerPlayer", heading: "Passing options in view" + (seen ? "" : ", head estimated from the run"),
      style: "vision", vmax: 1, values: values.filter(([, v]) => !Number.isNaN(v)) }];
  };
}
