---
hide:
  - navigation
  - toc
---

# 3D viewer

<div class="tv-live">
<iframe src="viewer/goal.html" title="3D viewer with the first goal of Sydney FC v Adelaide United" allowfullscreen loading="lazy"></iframe>
</div>

[Open in a new tab](viewer/goal.html){ .md-button target="_blank" }

This example shows 48 seconds of Sydney FC v Adelaide United, including J. Lolley's goal. Click on
"Lolley · goal" in the timeline to go to the goal. A computer with a graphics card is recommended.

- The cameras are below the pitch. They include the point of view of the selected player and a 2D
  board.
- "Layers" shows or hides each model.
- "Players" selects the players for which the layers are drawn.
- "Clips" lists the events of the passage.
- "What if" allows you to drag a player to another position. Every model that uses positions is
  computed again for the new positions, and drawn with dashed lines.

Bodies in grey are estimated, as there is no body pose for that player at that moment.

## Build your own

The viewer can be built for the two matches with body pose data, 1925299 and 1996435, either for a
passage without substitutions or gaps in the tracking, or for the whole match. See
[`trackviz.viewer`][trackviz.viewer] for the options.

<!-- README: 3D viewer, code -->
