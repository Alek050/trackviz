"""trackviz: one good-looking, honest visualisation per football tracking model, in 2D and 3D.

The modules, layer by layer, each usable alone:

    config       where the data lives: an argument, TRACKVIZ_DATA, or ./data
    io           the canonical frames and players tables, with SkillCorner read natively and any
                 tracking dataset kloppy reads turned into them
    kinematics   velocities inside continuous runs of frames, centred for drawing and causal for
                 models
    cache        per-match parquet, built once and loaded instantly
    pose         the 29-joint body pose of the matches that have it
    orientation  head, shoulder and hip angles, measured from pose or estimated from velocity
    vision       a player's probabilistic field of view, and what the other players hide from it
    layers       the layer interface: six output types, the plugin registry, moved frames tagged,
                 and each layer's validation card, the tests that pin its numbers
    events       dynamic events un-mirrored onto the tracking, the ones under way at a frame, and
                 the passing moment each option, run and possession was valued at
    phases       phases of play placed on the tracking, the team in possession they give a frame,
                 and the layer that names the phase under way
    timeline     the match on one axis of frames: phases as bands, goals and substitutions as marks
    scene        a match loaded once and served frame by frame as the context every layer reads
    movement     each player's trail into the frame and velocity at it
    pitch_control  each team's control of every spot, databallpy's Fernández & Bornn read the
                 right way round
    dominant_regions  each player's Voronoi cell, mplsoccer's
    recompute    the provider's geometric event attributes, recomputed from the tracking
    pressure     pressure on the carrier as the opponents' minimum arrival time, and its layer per
                 frame
    presets      the provider's own filters, over linked events
    formations   each team's formation and each player's role, unravelsports' EFPI through
                 kloppy, cached per match
    offside      offside positions by the tracked point or by a body's extent, the moment Law 11
                 judges them at, and the layer that draws them; never offences
    block        the defending block: its shape, width and depth, the provider's lines, its last
                 line, and the passing options that break them
    passing_options  the provider's passing options as lanes, with accessible-space's completion
    accessible_space  the space a team can reach, plain or dangerous, each defender's cover
                 shadow, and the completion of a pass in any direction, accessible-space's
    xg           a location xG on the shots of the matches present
    obso         the off-ball scoring opportunity on any xG its user gives
    marking      who marks whom, Franks et al.'s hidden Markov model fitted on these matches
    pressing     Pressing Intensity, unravelsports' functions called with the paper's roles
    refits       the marking fit and the lanes' floors refitted on the matches present, read back
                 by the layers, their shipped values where none is written
    player_view  what one player can see, Bekkers' field of view with what the others hide, and
                 how well the passer sees each passing option, Arbués-Sangüesa et al.'s value
    runs        the provider's off-ball runs, under way and coming, with their values at the
                 passing moment
    possession   the provider's pressure on the player on the ball, his options and the EPV
    engagements  the provider's on-ball engagements and the pressing chains they form
    maps         many events over a span of a match in one figure: a move numbered, the off-ball
                 runs, the line-breaking passes for and against, where a team presses, and the
                 zones of control
    whatif       a frame with players moved on it, flagged as not real, the way back to the real
                 one, and the provider's geometric attributes recomputed on it
    annealing    databallpy's simulated annealing over moved players, extended with the
                 objectives that recompute, the limits and a record of every step
    ball         the ball between two contacts as a football moves, a flight in closed form fitted
                 to the tracking, and the contacts read off the tracking and off a body
    avatar       MHR avatars fitted to the body pose and skinned as the 3D viewer draws them
    rotations    the bone rotations packed for a viewer, five bytes each
    kit          which part of an avatar each garment covers, and a keeper's gloves
    kitcolours   the kits' colours from the match sheet, a default pair where it gives none, and
                 each match's goalkeepers
    style        the colour and type standard: palettes by meaning, the colour-blind check, the
                 muted palette of a secondary layer, colour maps, the shipped fonts, and the 3D
                 viewer's tokens
    viz          the 2D renderers: the theme, the pitch, the header, legend and footer, the canvas
                 they are laid out on, the players and the ball, paths as the viewer's comet,
                 surfaces as fields by meaning or in the teams' shirts or as tiles sized by a
                 second value, marks as polygons, lines, arrows, dots, stars, discs holding a
                 number and tags, a value per player as a ring, widening with a number, or a tag,
                 a value per pair as a lane, both with their table beside the pitch, a value per
                 frame as a curve on the timeline under the pitch, and the video, a passage or an
                 annealing's search as an mp4 of the same figure, the models run on the tracked
                 frames alone

avatar and kit need the `avatars` extra; pitch_control, accessible_space, obso, pressing,
formations and annealing need the `models` extra, and passing_options for its expected
completion. annealing needs it to import, since it extends databallpy's classes. formations and
io.kloppy need the `kloppy` extra when called. The video's mp4 needs ffmpeg on the PATH.

The 3D viewer, `trackviz.viewer`, draws a window of a match with body pose as one page, every
player a body fitted to the pose and the layers over the turf; it needs the `avatars` extra too.
"""

__version__ = "0.1.0"
