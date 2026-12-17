/* The pressure on the ball on a frame with players moved: trackviz.pressure.ArrivalPressure, the least time any
   opponent needs to reach the carrier's spot under the Fujimura-Sugihara motion model (Narizuka et al. 2026,
   arXiv:2606.09452), solved as trackviz.pressure.arrival_times solves it, by bisection in p = (1 - e^(-alpha t)) /
   alpha, along which the centre of a player's reachable disc runs straight. Python evaluates every branch and keeps
   the one each player takes; the port evaluates only that one, on the same numbers. It reads the carrier, every
   player where he stands with his side, and the opponents' causal velocities as the cache has them. It returns one
   PerFrame, the time in seconds, NaN with nobody on the ball or the carrier off the frame, with any opponent's causal
   velocity missing, or with nobody arriving within the horizon. */
PORTS.arrival_pressure = (frame, given) => {
  const { alpha, vmax, horizon_s: horizon, bisections, axis_s: axis } = given;
  const end = (1 - Math.exp(-alpha * horizon)) / alpha;
  const bisect = (turns, a, b) => {
    for (let i = 0; i < bisections; i++) {
      const mid = (a + b) / 2;
      if (turns(mid)) b = mid;
      else a = mid;
    }
    return b;
  };
  const arrival = (k, [tx, ty]) => {
    const [px, py] = frame.xy[k], [vx, vy] = frame.vc[k], qx = tx - px, qy = ty - py;
    const qq = qx * qx + qy * qy, qv = qx * vx + qy * vy, s2 = vx * vx + vy * vy;
    // the gap from the disc's edge to the target at p, or its first or second derivative in p (pressure.py:59-67)
    const gap = (p, order) => {
      const dist = Math.sqrt(Math.max(qq - 2 * p * qv + p * p * s2, 0));
      if (order === 0) return dist - vmax * (-Math.log1p(-alpha * p) / alpha - p);
      const slope = (p * s2 - qv) / dist;
      if (order === 1) return slope - (vmax * alpha * p) / (1 - alpha * p);
      const d = 1 - alpha * p;
      return (s2 - slope * slope) / dist - (vmax * alpha) / (d * d);
    };
    if (gap(0, 0) <= 0) return 0;
    const p0 = Math.min(Math.max(s2 > 0 ? qv / s2 : 0, 0), end);
    const peak = gap(p0, 2) <= 0 ? p0 : gap(end, 2) >= 0 ? end : bisect((p) => gap(p, 2) <= 0, p0, end);
    const rises = gap(peak, 1) > 0;
    const p1 = !rises ? end : gap(p0, 1) > 0 ? p0 : bisect((p) => gap(p, 1) > 0, p0, peak);
    const p2 = !rises || gap(end, 1) >= 0 ? end : bisect((p) => gap(p, 1) <= 0, peak, end);
    const early = gap(p1, 0) <= 0, a = early ? 0 : p2, b = early ? p1 : end;
    return gap(b, 0) <= 0 ? -Math.log1p(-alpha * bisect((p) => gap(p, 0) <= 0, a, b)) / alpha : NaN;
  };
  const value = (() => {
    const c = frame.carrier;
    if (c === null) return NaN;
    const opp = frame.rows.filter((k) => frame.side[k] !== frame.side[c]);
    if (opp.some((k) => Number.isNaN(frame.vc[k][0]) || Number.isNaN(frame.vc[k][1]))) return NaN;
    return opp.map((k) => arrival(k, frame.xy[c])).reduce((best, t) => (t < best || Number.isNaN(best) ? t : best), NaN);
  })();
  return [{ type: "PerFrame", heading: "Pressure on the ball", style: "pressure", value, vmax: axis }];
};
