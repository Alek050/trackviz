/* Accessible space on a frame with players moved: trackviz.accessible_space.AccessibleSpace as the page builds it,
   accessible-space 2.1.1's DAS simulation (_accessible_space.js) read onto cells. It reads every player where he
   stands with his side and model velocity, the tracked ball, the side in possession in the phase under way, the
   player on the ball, whom the offside rule spares, and the way the home team attacks. It returns one Surface,
   the field C(x) the team in possession can reach, in [0, 1] on the cells of static() (both pitch edges), linear
   between the two rays either side of a cell and the two points along them, 0 past the last point; all 0 while
   the ball is out of play. */
PORTS.accessible_space = (frame, given) => {
  const { f32, simPlayers, direction, onPitch, needBall, counted, sweep } = ACCESSIBLE;
  const { atan2, floor, hypot, min, max, PI } = Math;
  const { x, y, sim } = given, n = sim.cos.length, T = sim.D.length, TAU = 2 * PI;
  const values = new Array(x.length * y.length).fill(0);
  if (frame.possession !== null) {
    needBall(frame);
    const ps = simPlayers(frame, frame.possession), field = new Float64Array(n * T);
    sweep(ps, frame, sim, [counted(ps, frame, direction(frame, frame.possession), -1)], (a, _, w) => {
      for (let t = 0; t < T; t++) field[a * T + t] = onPitch(w.X[t], w.Y[t], frame) ? f32(w.apd[t] * sim.step) : 0;
    });
    // grid() reads the ball back off the first point of the first ray, and turns from its angle: DAS sets both at 0
    const [bx, by] = frame.ball, ray = (i, j0, wr) => (1 - wr) * field[i * T + j0] + wr * field[i * T + j0 + 1];
    y.forEach((gy, r) => x.forEach((gx, q) => {
      const m = atan2(gy - by, gx - bx) % TAU, turn = (m < 0 ? m + TAU : m) / TAU * n;
      const i0 = floor(turn) % n, wa = turn - floor(turn), along = hypot(gx - bx, gy - by) / sim.step;
      const j0 = min(max(floor(along), 0), T - 2), wr = min(max(along - j0, 0), 1);
      values[r * x.length + q] = along > T - 1 ? 0 : (1 - wa) * ray(i0, j0, wr) + wa * ray((i0 + 1) % n, j0, wr);
    }));
  }
  return [{ type: "Surface", heading: "", style: "space", x, y, vmax: null, values, size: null, shade: null }];
};
