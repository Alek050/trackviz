/* Passing options on a frame with players moved: trackviz.passing_options.PassingOptions as the page builds it, on
   the moved branch, where SkillCorner's xThreat and xPass are not offered and each live option's lane carries
   the expected completion (xC) of a pass from the tracked ball towards its receiver where he stands, by the
   passer's team with the passer out of the race, accessible-space 2.1.1's get_expected_pass_completion
   (_accessible_space.js). It reads the live options in the events' order, every player where he stands with his
   side and model velocity, and the tracked ball. It returns one PerPair: per option [passer, receiver,
   MOVED_VALUE, xC in [0, 1], edge], the edge "accent" on the first option with the largest xC and "" elsewhere;
   no lanes when no option is live. */
PORTS.passing_options = (frame, given) => {
  const { simPlayers, simWork, needBall, passCompletion } = ACCESSIBLE;
  const { sim, moved_value: width } = given;
  if (frame.options.length) needBall(frame);
  const w = simWork(frame.ids.length, sim);
  const lanes = frame.options.map(([to, from]) => {
    const ps = simPlayers(frame, frame.side[from]), skip = ps.findIndex((p) => p.slot === from);
    return [from, to, width, passCompletion(ps, frame, sim, skip, frame.xy[to][0], frame.xy[to][1], w)];
  });
  // np.nanargmax: the first largest xC that is a number, none where no xC is
  const safest = lanes.reduce((best, lane, i) => (!Number.isNaN(lane[3]) && (best < 0 || lane[3] > lanes[best][3]) ? i : best), -1);
  return [{ type: "PerPair", heading: "", style: "options", pairs: lanes.map((lane, i) => [...lane, i === safest ? "accent" : ""]) }];
};
