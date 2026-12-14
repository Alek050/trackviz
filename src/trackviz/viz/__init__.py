"""The 2D renderers: the theme a figure is drawn in, and on top of it the pitch, the furniture and
the layers.

    theme      a palette with its logo, credit and type, set per call or for a block of code
    pitch      mplsoccer's pitch at the match's size, lines at their real width, flat or on turf,
               lying or upright
    turn       the frame and each output turned a quarter for an upright pitch, the drawing alone
    furniture  the header with its crest, chips, score bug and logo, the legend's keys and tables,
               the footer's caption and credit, and the tags a layer's words are drawn as
    canvas     a figure laid out in inches at 16:9 or 4:3, ready for layers, with the match sheet's
               chips, and `figure`, which draws any layers at a frame by what they return
    players    the players as tokens in their kits, the carrier ringed, and the ball and its shadow
    paths      the Paths output type drawn as the viewer's comet, what came next faded, and the
               velocity as an arrow
    surface    the Surface output type drawn as a field in the colour of what it means, its value
               setting its opacity in even steps, two teams in their shirts, or as tiles sized by a
               second value, and its colour bar in the legend
    marks      the Marks output type: polygons filled and edged, lines cased where they need it,
               arrows, points, stars, discs holding a number and tags, in a role's colour or each
               team's shirt, and their keys
    per_player the PerPlayer output type: a ring around each player a boolean holds for, a ring
               widening with a number, or a word over the player, in a role's colour, the values
               in a table beside the pitch and the ring's key
    per_pair   the PerPair output type: a lane from one player to another, as wide as its value
               and as solid as its strength, its edges and its word, the values in a table beside
               the pitch, and its keys
    timeline   the PerFrame output type as a curve on a strip under the pitch, and the match's
               marks along it
    who        any output kept to the players a figure is drawn for, every one, a team, one or
               several, by its type alone
    video      a passage, or an annealing's search step by step, as an mp4 of the canvas's
               figure: the models on the tracked frames alone, the frames between interpolated
               for display; imported by name (`from trackviz.viz import video`), so its command,
               `python -m trackviz.viz.video`, runs it fresh
"""
from . import (canvas, furniture, marks, paths, per_pair, per_player, pitch, players, surface,
               timeline, turn, who)
from .theme import Theme, current

__all__ = ["Theme", "canvas", "current", "furniture", "marks", "paths", "per_pair", "per_player",
           "pitch", "players", "surface", "timeline", "turn", "who"]
