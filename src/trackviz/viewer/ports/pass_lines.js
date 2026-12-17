/* The defending team's lines and the passing options that break them on a moved frame:
   trackviz.block.PassLines, which on a moved frame judges each live option with the written rule
   (recompute.line_break) from the carrier to the option's player, in the frame where the team on
   the ball attacks +x. One Marks of the lines, each held flat past its end player out to where an
   option goes around it; one Marks of the breaks, each option's path and a point where it crosses
   each line it breaks; and the words of each option's player, how it breaks the furthest line it
   breaks. With no organised defence, an empty Marks of each style. */
PORTS.pass_lines = (frame, given) => {
  const found = structureLines(frame, given.lines);
  if (!found) return [{ type: "Marks", heading: "", style: "kit", marks: [] }, { type: "Marks", heading: "", style: "line_breaks", marks: [] }];
  const { side, sg, lines } = found, at = (n) => frame.xy[n], seen = (n) => [sg * frame.xy[n][0], sg * frame.xy[n][1]];
  const breaks = [], held = [], said = new Map();
  for (const [player, carrier] of frame.options) {
    const a = at(carrier), b = at(player), d = [b[0] - a[0], b[1] - a[1]];
    const hits = lines.map(([name, slots]) => {
      const kind = Math.hypot(d[0], d[1]) < given.min_pass ? null : lineBreak(slots.map(seen), seen(carrier), seen(player), given.forward, given.gap);
      return kind ? [name, kind, crossingOf(slots.map(at), a, b, frame.width)] : null;
    }).filter((h) => h && h[2] !== null);
    if (!hits.length) continue;
    breaks.push(["line", [a, b], "Passing option that breaks a line", null, "dot"], ...hits.map(([, , hit]) => ["point", [hit], "", null, "dot"]));
    for (const [name, , hit] of hits) {
      const end = endPassed(lines.find(([n]) => n === name)[1].map(at), hit);
      if (end) held.push(["line", [end, hit], "", side, "dot"]);
    }
    // the furthest line it breaks, in the provider's order of its lines
    const [name, kind] = hits.reduce((m, h) => (given.order.indexOf(h[0]) < given.order.indexOf(m[0]) ? h : m));
    said.set(player, `${kind[0].toUpperCase()}${kind.slice(1)} the ${given.line_words[name]}`);
  }
  const out = [
    { type: "Marks", heading: "Defending lines", style: "kit", marks: [...lines.map(([, slots]) => ["line", slots.map(at), "", side, "dot"]), ...held] },
    { type: "Marks", heading: "Line breaks", style: "line_breaks", marks: breaks }];
  if (given.words && said.size) out.push({ type: "PerPlayer", heading: "", style: "line_breaks", vmax: null, values: [...said] });
  return out;
};
