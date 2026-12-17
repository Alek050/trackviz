/* Who marks whom on a moved frame: trackviz.marking.Marking on the frame alone (frame_only), one
   step of its forward pass, as layers.run gives it with players moved (Franks, Miller, Bornn and
   Goldsberry 2015, fitted here). Each outfield player of the team out of possession, in a phase the
   layer draws in, is set against each outfield attacker: the log density of where he stands about
   the spot a marker of that attacker would take, gamma_o of the attacker, gamma_b of the tracking's
   ball and gamma_g of the centre of the goal he defends, `sigma` metres each way, turned into a
   share over the attackers; a share at `floor` or more is a lane, as solid as it, in the order of
   the defenders' and then the attackers' ids. One PerPair, with no lane out of play, outside the
   phases or with no ball. */
PORTS.marking = (frame, given) => {
  const out = { type: "PerPair", heading: "", style: "marking", pairs: [] };
  const phase = frame.phase, [bx, by] = frame.ball;
  if (!phase || (given.phases && !given.phases.includes(phase.out)) || Number.isNaN(bx) || Number.isNaN(by)) return [out];
  const defending = phase.in === "home" ? "away" : "home";
  // marking.goal: the end the defending team's opponents attack in this period
  const gx = ((defending === "home") === (frame.home_attacks === 1) ? -1 : 1) * frame.length / 2;
  const outfield = frame.ids.map((id, n) => [id, n]).filter(([, n]) => !frame.keeper[n]).sort((a, b) => a[0] - b[0]);
  const marking = outfield.filter(([, n]) => frame.side[n] === defending), marked = outfield.filter(([, n]) => frame.side[n] !== defending);
  const [go, gb, gg] = given.gamma, s2 = given.sigma ** 2, k = marked.length;
  const spots = marked.map(([, n]) => [go * frame.xy[n][0] + gb * bx + gg * gx, go * frame.xy[n][1] + gb * by + gg * 0]);
  for (const [, j] of marking) {
    const [x, y] = frame.xy[j];
    const logE = spots.map(([sx, sy]) => -((x - sx) * (x - sx) + (y - sy) * (y - sy)) / (2 * s2) - Math.log(2 * Math.PI * s2));
    // scaled as the forward pass scales it, from the largest, under a uniform prior over the attackers
    const peak = Math.max(...logE), a = logE.map((v) => Math.exp(v - peak) / k), scale = a.reduce((p, q) => p + q, 0);
    a.forEach((v, m) => {
      const sure = v / scale;
      if (sure >= given.floor) out.pairs.push([j, marked[m][1], given.width ?? sure, sure, null]);
    });
  }
  return [out];
};
