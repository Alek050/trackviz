/* What several ports share (trackviz.viewer.ports), loaded before them. A port reads its frame as
   trackviz.viewer.moved.inputs writes it: players by slot, NaN for a missing number. */

// trackviz.pitch_control.velocities: the causal velocity, the centred one where either causal component is missing
const modelVelocity = (frame, k) => (Number.isNaN(frame.vc[k][0]) || Number.isNaN(frame.vc[k][1]) ? frame.v[k] : frame.vc[k]);
