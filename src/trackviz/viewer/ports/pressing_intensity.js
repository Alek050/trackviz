/* Pressing Intensity on a frame with players moved: trackviz.pressing.PressingIntensity as the page builds it, each
   defender's chance of reaching each attacker by unravelsports 1.2.1's time_to_intercept and probability_to_intercept
   (unravel/soccer/models/utils.py), called with the paper's roles, the defenders pressing (Bekkers 2025, Eq. 1-5).
   It reads the side in possession, every player where he stands with his side and model velocity, the carrier, the
   tracked ball and, from the port's own inputs, the ball's velocity off the frame before; the cache's row order sets
   the order of the defenders and attackers, and so the bits of the pressure's product. Positions are in 3D as the
   library takes them, the players on the ground and the ball at its height.

   In play it returns a PerPair, per defender and attacker whose chance reaches the floor [defender, attacker, chance,
   chance, null], and a PerPlayer of the pressure on each attacker, one minus the product of each defender's miss,
   where it reaches the floor, both in [0, 1]; out of play, the layer's one empty PerPair. */
PORTS.pressing_intensity = (frame, given) => {
  const { floor, speed_threshold: slow, within_s: within, reaction_s: react, max_speed: top, sigma } = given;
  const on = frame.possession;
  if (on === null) return [{ type: "PerPair", heading: "", style: "pressure", pairs: [] }];
  const pressing = on === "home" ? "away" : "home";
  const att = frame.rows.filter((k) => frame.side[k] === on), def = frame.rows.filter((k) => frame.side[k] === pressing);
  const targets = att.map((k) => [...frame.xy[k], 0, ...modelVelocity(frame, k), 0]);
  const vb = frame.extra.pressing_intensity.ball_velocity;
  const merged = vb !== null && att.includes(frame.carrier);
  if (merged) targets.push([...frame.ball, ...vb]);
  const norm = (x, y, z) => Math.sqrt(x * x + y * y + z * z);
  // a defender's u = (p + v) - p and his spot after the reaction have no height, his p and v having none; the
  // epsilon is utils.py:85's and the exponent's clip utils.py:12's
  const chances = (k) => {
    const [px, py] = frame.xy[k], [vx, vy] = modelVelocity(frame, k);
    const ux = px + vx - px, uy = py + vy - py, uz = 0, um = norm(ux, uy, uz);
    const rx = px + vx * react, ry = py + vy * react, rz = 0;
    return targets.map(([qx, qy, qz, wx, wy, wz]) => {
      const dx = qx + wx, dy = qy + wy, dz = qz + wz, tx = dx - px, ty = dy - py, tz = dz;
      const angle = Math.acos((ux * tx + uy * ty + uz * tz) / (um * norm(tx, ty, tz) + 1e-10));
      const t = (um * angle) / Math.PI + react + norm(dx - rx, dy - ry, dz - rz) / top;
      return 1 / (1 + Math.exp(Math.min(Math.max((-Math.PI / Math.sqrt(3) / sigma) * (within - t), -700), 700)));
    });
  };
  const c = def.map((k) => {
    const row = chances(k), [vx, vy] = modelVelocity(frame, k);
    if (merged) {
      const j = att.indexOf(frame.carrier), a = row[j], b = row.pop();
      row[j] = Number.isNaN(a) ? b : Number.isNaN(b) ? a : Math.max(a, b);
    }
    return slow && Math.sqrt(vx * vx + vy * vy) < slow ? row.map(() => 0) : row;
  });
  const pairs = def.flatMap((d, i) => att.flatMap((a, j) => (c[i][j] >= floor ? [[d, a, c[i][j], c[i][j], null]] : [])));
  const values = att.flatMap((a, j) => {
    const pressure = 1 - c.reduce((miss, row) => miss * (1 - (Number.isNaN(row[j]) ? 0 : row[j])), 1);
    return pressure >= floor ? [[a, pressure]] : [];
  });
  // pressing.py:180-190: the headings and the pressure's fixed top
  return [{ type: "PerPair", heading: "Chance a defender reaches each attacker", style: "pressure", pairs },
          { type: "PerPlayer", heading: "Pressure on each attacker", style: "pressure", vmax: 1.0, values }];
};
