/* The defending team's lines on a moved frame: trackviz.block.DefensiveLines, the provider's
   structure of the player possession under way refilled by depth from where the outfield
   defenders stand (structureLines), each line joining its players across the pitch. One Marks in
   the kits, with no line without an organised defence. */
PORTS.defensive_lines = (frame, given) => {
  const out = { type: "Marks", heading: "", style: "kit", marks: [] };
  const found = structureLines(frame, given.lines);
  if (found) for (const [, slots] of found.lines) out.marks.push(["line", slots.map((n) => frame.xy[n]), "", found.side, "dot"]);
  return [out];
};
