/* The defending team's last line on a moved frame: trackviz.block.LastLine from the tracking, a
   line across the pitch at the deepest outfield player of the team defending, and over the top
   touchline how far it stands from its own goal (recompute.last_defensive_line_x). The team is the
   possession's opponents, else the phase's, which no move changes; the provider's own line is not
   offered on a moved frame. One Marks in the kits. */
PORTS.last_line = (frame, given) => {
  const out = { type: "Marks", heading: "", style: "kit", marks: [] };
  const side = frame.held ? otherSide(frame.held.side) : frame.possession ? otherSide(frame.possession) : null;
  if (side === null || given.source === "provider") return [out];
  // the pitch turned so the team on the ball attacks +x, as recompute.Scene.of turns it
  const attacking = otherSide(side), sg = attacking === "home" ? frame.home_attacks : -frame.home_attacks;
  const deep = frame.rows.filter((n) => frame.side[n] !== attacking && !frame.keeper[n]);
  if (!deep.length) return [out];
  const xm = Math.max(...deep.map((n) => sg * frame.xy[n][0])), x = sg * xm, top = frame.width / 2;
  out.marks.push(["line", [[x, -top], [x, top]], "", side, "dot"]);
  if (given.height) out.marks.push(["label", [[x, top + given.words]], `${fmt0(frame.length / 2 - xm)} m from goal`, side, "dot"]);
  return [out];
};
