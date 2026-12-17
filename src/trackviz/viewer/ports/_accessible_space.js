/* accessible-space 2.1.1's pass simulation (core.py:99-389), which trackviz.accessible_space runs for three layers
   with two parameter sets that each port's static() reads off the library: DAS's for accessible_space and
   cover_shadow (get_dangerous_accessible_space, interface.py:811-1021), xC's for passing_options
   (get_expected_pass_completion, interface.py:534-793). A pass leaves the ball along a ray at each speed of a grid;
   each player's time to arrive at each point of the ray becomes an interception rate, the team sums of the rates
   the chance the ball is still loose, and the attack's possibility density along the ray the largest of its
   players'. Metres from the centre spot, seconds. Held in one object, ACCESSIBLE, since every port shares a scope,
   with Math's functions taken once: a lookup of a global costs a call in node's vm, where the check runs it.

   The library computes in float32 (use_float32), so each float32 step here is a double rounded with fround, which
   for +, -, *, / and sqrt is numpy's float32 result to the bit; the players are summed one by one in ascending
   player_id, as einsum sums them. numpy's float32 exp, cos and sin are SIMD kernels that miss the correctly
   rounded value by an ulp or two on many inputs: the DAS directions' cosines and sines come from static(), as
   numpy computes them, and each port's TOLERANCE says what the other ulps leave. */
const ACCESSIBLE = (() => {
  const { fround: f32, sqrt, abs, exp, max, min, atan2, cos, sin } = Math, { isNaN } = Number, INF = Infinity;

  // the order of the library's pivot, ascending player_id (transform_into_arrays, interface.py:182-207)
  function simPlayers(frame, side) {
    return frame.ids.map((_, k) => k).sort((a, b) => frame.ids[a] - frame.ids[b]).map((k) => {
      const [vx, vy] = modelVelocity(frame, k);
      return { slot: k, x: frame.xy[k][0], y: frame.xy[k][1], vx, vy, att: frame.side[k] === side };
    });
  }

  function simWork(n, sim) {
    const T = sim.D.length, V = sim.div.length, row = () => new Float32Array(T);
    return { X: row(), Y: row(), tta: row(), sa: row(), sd: row(), pa: row(), po: row(), apd: row(),
      rt: new Float32Array(n * V * T), pd: new Float32Array(n * T) };
  }

  const direction = (frame, side) => (side === "home" ? frame.home_attacks : -frame.home_attacks);
  const onPitch = (x, y, frame) => abs(x) <= f32(frame.length / 2) && abs(y) <= f32(frame.width / 2);

  function needBall(frame) {
    if (isNaN(frame.ball[0]) || isNaN(frame.ball[1])) throw new Error("accessible space needs the ball's position at the frame");
  }

  // approx_two_point_time_to_arrive (motion_models.py:22-65); its distance test squares in float32, its hypot in a double
  function arrive(p, X, Y, sim, out) {
    const { vel, ti, tol } = sim;
    const mx = f32(p.x + f32(p.vx * ti)), my = f32(p.y + f32(p.vy * ti));
    const rv = sim.use_max ? min(f32(f32(sqrt(f32(f32(p.vx * p.vx) + f32(p.vy * p.vy)))) + sim.reach), sim.vmax) : vel;
    for (let t = 0; t < X.length; t++) {
      const dx = f32(p.x - X[t]), dy = f32(p.y - Y[t]);
      let s;
      if (f32(sqrt(f32(f32(dx * dx) + f32(dy * dy)))) < tol) s = f32(f32(sqrt(dx * dx + dy * dy)) / vel);
      else {
        const ex = f32(mx - X[t]), ey = f32(my - Y[t]);
        s = f32(f32(f32(sqrt(f32(f32(ex * ex) + f32(ey * ey)))) / rv) + ti);
      }
      out[t] = isNaN(s) ? INF : s;
    }
  }

  /* One ray from the ball at the angle of cosine c and sine s: its points (core.py:217-219) and each player's rate
     at each speed and point, numexpr's float32 expression op by op (core.py:252-266), 0 where his time is infinite
     and for `skip`, the passer xC leaves out of the race (core.py:242-247). */
  function ray(ps, ball, c, s, sim, w, skip) {
    const { D, Tb, div, b0, b1 } = sim, T = D.length, V = div.length, { X, Y, tta, rt } = w;
    for (let t = 0; t < T; t++) { X[t] = f32(ball[0] + f32(c * D[t])); Y[t] = f32(ball[1] + f32(s * D[t])); }
    rt.fill(0);
    for (let i = 0; i < ps.length; i++) {
      if (i === skip) continue;
      arrive(ps[i], X, Y, sim, tta);
      for (let k = 0; k < V; k++) for (let t = 0; t < T; t++) {
        if (tta[t] === INF) continue;
        const z = f32(b0 + f32(b1 * f32(tta[t] - Tb[k * T + t])));
        rt[(i * V + k) * T + t] = f32(0.5 * f32(f32(z / f32(1 + abs(z))) + 1) / div[k]);
      }
    }
  }

  function loose(sum, Tb, k, out) {
    const T = sum.length;
    let acc = 0;
    out[0] = 1;
    for (let t = 1; t < T; t++) {
      acc = f32(acc + f32(f32(0.5 * f32(sum[t - 1] + sum[t])) * f32(Tb[k * T + t] - Tb[k * T + t - 1])));
      out[t] = exp(-acc);
    }
  }

  /* The attack's possibility density along the ray into w.apd (core.py:270-345), counting the players `live` marks
     and the rest as the library counts an offside or a missing player, with a rate of 0: the team sums, the chance
     each team has not reached the ball by the trapezoid over the ball's times (:278-293), each player's density
     against the other team's, its largest over the speeds, scaled per ray where the set normalises (:328-338), and
     the attack's largest, 0 at least. A Float32Array store rounds as numpy's float32 result does. */
  function density(ps, live, sim, w) {
    const { Tb, DT, R } = sim, T = sim.D.length, V = DT.length, n = ps.length, { rt, pd, sa, sd, pa, po, apd } = w;
    pd.fill(0);
    for (let k = 0; k < V; k++) {
      sa.fill(0); sd.fill(0);
      for (let i = 0; i < n; i++) {
        if (!live[i]) continue;
        const acc = ps[i].att ? sa : sd, o = (i * V + k) * T;
        for (let t = 0; t < T; t++) acc[t] += rt[o + t];
      }
      loose(sa, Tb, k, pa); loose(sd, Tb, k, po);
      for (let i = 0; i < n; i++) {
        if (!live[i]) continue;
        const opp = ps[i].att ? po : pa, o = (i * V + k) * T, q = i * T;
        for (let t = 0; t < T; t++) pd[q + t] = max(pd[q + t], f32(f32(f32(opp[t] * rt[o + t]) * DT[k]) / R));
      }
    }
    if (sim.normalize) {
      let top = 0;
      for (let j = 0; j < pd.length; j++) top = max(top, f32(pd[j] * R));
      for (let j = 0; j < pd.length; j++) pd[j] /= top;
    }
    apd.fill(0);
    for (let i = 0; i < n; i++) if (ps[i].att) for (let t = 0; t < T; t++) apd[t] = max(apd[t], pd[i * T + t]);
  }

  /* Who DAS counts for the attack under the offside rule (core.py:184-203): everyone but `gone`, and no attacker
     past the line, the second-last defender's or the ball's, in the half he attacks, unless he is the player on the
     ball. d is +1 where the attack runs towards +x. */
  function counted(ps, frame, d, gone) {
    let first = -INF, second = -INF, n = 0;
    ps.forEach((p, i) => {
      // the library counts a defender with no x as an attacker (core.py:191-192)
      if (p.att || i === gone || Number.isNaN(p.x)) return;
      const x = p.x * d;
      n++;
      if (x >= first) { second = first; first = x; } else if (x > second) second = x;
    });
    const line = max(n >= 2 ? second : INF, frame.ball[0] * d);
    return ps.map((p, i) => i !== gone && !(p.att && p.x * d > line && p.x * d > 0 && p.slot !== frame.carrier));
  }

  // passes in each DAS direction for each of `lives` (`counted`); each(a, v, w) reads ray a's points and density
  function sweep(ps, frame, sim, lives, each) {
    const w = simWork(ps.length, sim);
    for (let a = 0; a < sim.cos.length; a++) {
      ray(ps, frame.ball, sim.cos[a], sim.sin[a], sim, w, -1);
      lives.forEach((live, v) => { density(ps, live, sim, w); each(a, v, w); });
    }
  }

  /* xC of a pass from the ball towards (tx, ty) with `skip` out of the race (interface.py:700-783): the attack's
     running largest possibility times the step (core.py:351), held from the last point on the pitch (clip,
     core.py:573-590), at the ray's end, in [0, 1]. */
  function passCompletion(ps, frame, sim, skip, tx, ty, w) {
    const phi = f32(atan2(ty - frame.ball[1], tx - frame.ball[0]));
    ray(ps, frame.ball, f32(cos(phi)), f32(sin(phi)), sim, w, skip);
    density(ps, ps.map(() => true), sim, w);
    let top = 0, held = 0;
    for (let t = 0; t < sim.D.length; t++) {
      top = max(top, w.apd[t]);
      if (onPitch(w.X[t], w.Y[t], frame)) held = f32(top * sim.R);
    }
    return min(max(held, 0), 1);
  }

  return { f32, simPlayers, simWork, direction, onPitch, needBall, counted, sweep, passCompletion };
})();
