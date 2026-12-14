"""The 3D viewer: a window of a match with body pose as one three.js page, every player a body
fitted to the pose and dressed in the sheet's kit, the ball a football's flight between its
touches, and the provider's events and the package's layers switched on frame by frame over the
turf.

A window is a stretch of one unbroken run of tracked frames (`Window`). `trackviz.viewer.data`
builds what the page draws of it: the bodies, fitted on the graphics card where there is one, the
ball, the offside reading off the bodies as drawn, the events. `trackviz.viewer.pack` packs it
into one gzipped binary, and `trackviz.viewer.page` writes the page, the package's own
`page.html` with an index of its windows inlined, the windows inline too for a single one or
beside it for a whole match. It needs the `avatars` extra.

    python -m trackviz.viewer MATCH FIRST LAST --out page.html      # a window, all in one file
    python -m trackviz.viewer MATCH --out match.html                # the whole match
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import pose, style

# The palette the page is drawn in, trackviz's dark one: its tokens go into the page's :root, and a
# goalkeeper's kit stands apart from its layers and its turf (`kitcolours.keepers`).
PALETTE = style.palette("trackviz", "dark")


@dataclass(frozen=True)
class Window:
    """A stretch of one match to build: tracking frames f0 to f1 at 10 fps, both included, in one
    period and one unbroken run of frames that carry the 22."""

    match_id: int
    f0: int
    f1: int

    @property
    def p0(self) -> int:
        """Its first pose frame."""
        return int(np.ceil(pose.pose_frame(self.f0)))

    @property
    def p(self) -> int:
        """How many pose frames it holds."""
        return int(np.floor(pose.pose_frame(self.f1))) - self.p0 + 1
