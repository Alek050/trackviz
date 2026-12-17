/* The defending team's shape on a moved frame: trackviz.block.Block, its convex hull as mplsoccer
   gives it (scipy's Qhull) and its depth and width as dimension lines in the pitch's margin, each
   with a tick at either end and its metres (block._extents). The team is the one out of possession
   in the phase under way, which no move changes; one Marks in the kits, with no mark while the ball
   is out of play or with fewer than three players. */
PORTS.block = (frame, given) => {
  const out = { type: "Marks", heading: "", style: "kit", marks: [] };
  const side = frame.possession ? otherSide(frame.possession) : null;
  const team = frame.rows.filter((n) => frame.side[n] === side && (given.keeper || !frame.keeper[n]));
  if (side === null || team.length < 3) return [out];
  const pts = team.map((n) => frame.xy[n]), xs = pts.map((q) => q[0]), ys = pts.map((q) => q[1]), hull = convexHull(pts);
  // every player on one line: a shape with no area, which the layer draws as none
  if (hull.length < 3) return [out];
  const mark = (kind, xy, text = "") => out.marks.push([kind, xy, text, side, "dot"]);
  mark("polygon", hull);
  if (!given.extents) return [out];
  // a team defends the goal behind it: the left one when it attacks to the right
  const back = (side === "home") === (frame.home_attacks === 1) ? -1 : 1;
  const top = frame.width / 2, end = back * frame.length / 2, tick = given.tick;
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  const over = top + given.extent, beyond = end + back * given.extent;
  mark("line", [[x0, over], [x1, over]]);
  mark("line", [[beyond, y0], [beyond, y1]]);
  for (const v of [x0, x1]) mark("line", [[v, over - tick], [v, over + tick]]);
  for (const v of [y0, y1]) mark("line", [[beyond - tick, v], [beyond + tick, v]]);
  mark("label", [[(x0 + x1) / 2, top + given.words]], `Depth ${fmt0(x1 - x0)} m`);
  mark("label", [[end + back * given.words, (y0 + y1) / 2]], `Width ${fmt0(y1 - y0)} m`);
  return [out];
};
