/* Cover shadows on a frame with players moved: trackviz.accessible_space.CoverShadow as the page builds it, the
   dangerous accessible space (DAS) the attack gains when a defender leaves the pitch, as accessible-space 2.1.1's
   get_das_covered defines it (_accessible_space.js). It reads what accessible_space reads; the simulation without
   a defender drops him from the race and from the offside line, which can leave attackers offside, so a shadow can
   be below 0. DAS is the attack's density over the pitch weighed by V(x), the package's location xG (trackviz.xg)
   on the attack's way, times each grid point's area, summed in float64 in order where numpy sums pairwise, a
   difference in the last bits. It returns one PerPlayer, each defender's DAS shadow in square metres; none while
   the ball is out of play. */
PORTS.cover_shadow = (frame, given) => {
  const { simPlayers, direction, onPitch, needBall, counted, sweep } = ACCESSIBLE;
  const { hypot, min, max, abs, acos, exp } = Math;
  const out = { type: "PerPlayer", heading: "", style: "cover", vmax: null, values: [] };
  if (frame.possession === null) return [out];
  needBall(frame);
  const { sim, dr, dA, coef, post_y: post } = given, T = sim.D.length, goal = frame.length / 2;
  const ps = simPlayers(frame, frame.possession), d = direction(frame, frame.possession);
  const defenders = ps.flatMap((p, i) => (p.att ? [] : [i]));
  const lives = [-1, ...defenders].map((gone) => counted(ps, frame, d, gone));
  const das = new Float64Array(lives.length), value = new Float64Array(T);
  // trackviz.xg.value at a spot in the attack's frame: distance to the mouth and the angle between the posts' centres
  const xgAt = (x, y) => {
    const ax = goal - x, ay = post - y, by = -post - y, norm = hypot(ax, ay) * hypot(ax, by);
    const cos = norm > 0 ? (ax * ax + ay * by) / norm : 0, dist = hypot(x - goal, y - min(max(y, -post), post));
    return 1 / (1 + exp(-(coef[0] + (dist * coef[1] + abs(acos(min(max(cos, -1), 1))) * coef[2]))));
  };
  sweep(ps, frame, sim, lives, (a, v, w) => {
    if (v === 0) for (let t = 0; t < T; t++) value[t] = xgAt(w.X[t] * d, w.Y[t] * d);
    for (let t = 0; t < T; t++) if (onPitch(w.X[t], w.Y[t], frame)) das[v] += value[t] * w.apd[t] * dr[t] * dA[a * T + t];
  });
  out.values = defenders.map((i, k) => [ps[i].slot, das[k + 1] - das[0]]);
  return [out];
};
