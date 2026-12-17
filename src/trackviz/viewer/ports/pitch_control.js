/* trackviz.pitch_control on a frame with players moved: the home team's control of every cell of the
   layer's grid, 1.0 minus databallpy's sigmoid of away minus home (_databallpy.js), from the players
   where they stand, the velocity a model reads (causal, the centred one where it is missing) and the
   tracking's ball. One diverging Surface, its teams ("away", "home"), with no top of its own. */
PORTS.pitch_control = (frame, given) => [{ type: "Surface", heading: "", style: "kit", x: given.x, y: given.y, vmax: null,
  values: Array.from(DATABALLPY.homeControl(frame, given)), size: null, shade: null }];
