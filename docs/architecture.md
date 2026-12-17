# Architecture: how the package is put together

Layers, data flow, the visual grammar and the 3D viewer. A piece moves from designed to built here
once its module exists and its test passes.

## What it is

A Python package that draws each widely used football tracking model one standard way, good-looking
and honest, with a 3D viewer for the matches that carry body pose. Hand it a match or a frame and it
returns the figure. Everything that brands a figure is a parameter with a recommended default, so
nobody edits the source to put a club's logo and colours on it.

**Provider quality, in the open.** Providers already show their data well in their own paid tools;
whoever builds their own, a paper or a club without the budget, is left with old, plain pictures.
The package closes that gap.

**A tool, not a question.** The entry does not answer one question. It is an environment, in 2D on
every match and in 3D on the two pose matches, where every model and every value SkillCorner ships
is a filter switched on frame by frame, and whoever uses it, coach or scout, decides what to see.

### Scope

| | in the entry, 18 December 2026 | the future delivery, if it wins |
|---|---|---|
| data | SkillCorner's twenty matches, read natively, on tables named after CDF's fields, and every provider kloppy reads, for the layers drawn from positions | a CDF writer and readers |
| 2D | every layer of `layers.md`, as figure and as video | a vertical pitch, which every renderer would have to draw across its axes |
| 3D | the two pose matches, with a GPU or without one: avatars, every player moving, a free camera, any player's view with head yaw and pitch and its field in elevation, every layer as a filter | occlusion by bodies with height |
| moving players | marked as not real, recompute what can be recomputed, the annealing over it, one button back to the real frame | |
| models | the provider's, its deep models drawn as their values, and the published ones of the layers below | |
| interaction | the 3D page as a static export, a window's page and its data in one file | a local server that hands the page frames and layers as they are asked for, and the chat entry point |
| words | a demo outside the package, one frame's pitch control put into a short football paragraph by wordalisation (`prototypes/words/`) | the figures in words for every layer |

The canonical tables are provider-agnostic by design, so a provider enters with a reader, not a
redesign.

The Cup's rules, on pysport.org, fix three shapes of the entry: a video of three minutes at most in
the author's voice, a README of 1000 words in the author's own words, aligned with the video, with
two figures or tables in total, and a repository that runs out of the box in a clean environment
with `LICENSE.md`. They allow prior work when it is licensed and declared, and forbid the entry
from being it (`LICENSE.md`, "Prior work").

## Layers

| layer | module | status |
|---|---|---|
| where the data lives | `trackviz.config` | built |
| canonical tables, SkillCorner reader | `trackviz.io`, `trackviz.io.skillcorner` | built |
| velocities, centred for drawing and causal for models | `trackviz.kinematics` | built |
| per-match parquet cache | `trackviz.cache` | built |
| body pose | `trackviz.pose` | built |
| orientation, measured and estimated | `trackviz.orientation` | built |
| field of view and occlusion | `trackviz.vision` | built |
| layer interface, output types, registry, and each layer's validation card | `trackviz.layers` | built |
| events placed on the tracking, and the passing moment each option, run and possession was valued at | `trackviz.events` | built |
| phases on the tracking, the events' possession per frame, and the layer that names the phase under way | `trackviz.phases` | built |
| the match on one axis of frames | `trackviz.timeline` | built |
| a match loaded once and served frame by frame as a layer's context, with the stretch of frames a trail reads, the score, the clock, the frames in play and the ball's touches | `trackviz.scene` | built |
| the provider's geometric attributes, recomputed | `trackviz.recompute` | built |
| pressure as the opponents' minimum arrival time, and its layer per frame | `trackviz.pressure` | built |
| the provider's own filters as presets, over linked events | `trackviz.presets` | built |
| each team's formation and each player's role, unravelsports' EFPI through kloppy, cached per match | `trackviz.formations` | built |
| offside positions by the tracked point or by a body, and the layer that draws them, live and held from a pass or a shot | `trackviz.offside` | built |
| the defending block: its shape, width and depth, the provider's lines, its last line, and the passing options that break them, through or around | `trackviz.block` | built |
| the ball between two contacts as a football moves, a flight in closed form fitted to the tracking, and the contacts read off the tracking and off a body | `trackviz.ball` | built |
| avatars fitted to the pose, and their kits | `trackviz.avatar`, `trackviz.kit` | built |
| a stride for a body the pose does not resolve, lent by a measured body that moved as the tracking moves it | `trackviz.strides` | built; its configuration kept by its preregistered measure (`research/checks/render3d_strides.prereg.md`) |
| the kits' colours from the sheet, a default pair where it gives none, and the goalkeepers' per match, without torch | `trackviz.kitcolours` | built |
| each bone's rotation packed in five bytes for the viewer | `trackviz.rotations` | built |
| the colour and type standard: palettes by meaning, the colour-blind check, the muted palette of a secondary layer, colour maps, fonts | `trackviz.style` | built |
| pitch control: databallpy's Fernández & Bornn, read the right way round | `trackviz.pitch_control` | built |
| dominant regions: each player's Voronoi cell, mplsoccer's | `trackviz.dominant_regions` | built |
| the provider's passing options as lanes, with accessible-space's expected completion, their values a table | `trackviz.passing_options` | built |
| accessible-space's pass completion, the space a team can reach, plain or dangerous, and each defender's cover shadow | `trackviz.accessible_space` | built |
| off-ball scoring opportunity: databallpy's control without the attackers in an offside position, Spearman's transition and an xG its user gives | `trackviz.obso` | built |
| a location xG on the shots of the matches present, the value dangerous space weighs each spot by, and any user's xG in its place (`trackviz.accessible_space.Value`) | `trackviz.xg` | built; kept by its preregistered measure (`research/checks/das_xg.prereg.md` and its deviation) |
| who marks whom: Franks et al.'s hidden Markov model, fitted on these matches | `trackviz.marking` | built; its method kept by its preregistered measure (`research/checks/marking.prereg.md`), its parameters refitted on the matches present |
| Pressing Intensity: unravelsports' functions called with the paper's roles | `trackviz.pressing` | built |
| what a script refits on the matches present and the layers read back, the marking model's fit and the floors of the marking and pressing lanes, with the shipped values where none is written | `trackviz.refits` | built |
| what one player can see: Bekkers' field of view with what the others hide, the head measured from the pose or estimated from the run; and how well the passer sees each passing option, Arbués-Sangüesa et al.'s value per receiver on that field | `trackviz.player_view` | built |
| the provider's off-ball runs, under way and coming, with their values at the passing moment | `trackviz.runs` | built |
| the provider's pressure on the player on the ball, his options and the EPV | `trackviz.possession` | built |
| the provider's on-ball engagements and the pressing chains they form | `trackviz.engagements` | built |
| many events of a match, a team or a player over a span in one figure: a move numbered, the off-ball runs, the line-breaking passes for and against, where a team presses and the zones of control | `trackviz.maps` | built |
| the other models, a module each, wrapped or implemented | `trackviz.<model>` | designed |
| the theme a figure is drawn in, per call or for a block, and the muted theme of a secondary layer | `trackviz.viz.theme` | built |
| the pitch at the match's size, flat or on turf, lines at real width, lying as tracked or upright with a goal on top, the frame and each output turned for the drawing alone | `trackviz.viz.pitch`, `trackviz.viz.turn` | built |
| header, chips, logo, legend, tables and footer, in inches at a fixed size, 16:9 or 4:3, and the tags a layer's words are drawn as, set off every player | `trackviz.viz.furniture`, `trackviz.viz.canvas` | built |
| the players in their kits and the ball, which every layer sits on | `trackviz.viz.players` | built |
| the players' movement: trails and velocities | `trackviz.movement` | built |
| the layers drawn by output type | `trackviz.viz` | paths, surfaces as fields or tiles, marks with their stars, arrows and numbered discs, values per player and per pair, and values per frame on the timeline under the pitch built (`trackviz.viz.paths`, `.surface`, `.marks`, `.per_player`, `.per_pair`, `.timeline`), and any layers' figure at a frame or a map's over its span (`trackviz.viz.canvas.figure`) |
| whom a figure draws its layers for, every player, a team, one or several, by output type | `trackviz.viz.who` | built |
| a passage, or an annealing's search step by step, as an mp4 of the standard figure, the models run on the tracked frames alone and the frames between interpolated for display | `trackviz.viz.video` | built |
| a frame with players moved on it, each flagged, the way back to the real one, where each moved player really was, and the provider's attributes recomputed on it | `trackviz.whatif` | built |
| the annealing over moved players: databallpy's, extended with the objectives that recompute here, the limits and an algorithm that records every step | `trackviz.annealing` | built |
| 3D viewer: a window's bodies, ball and offside reading, packed into the package's three.js page with every registered layer of one frame drawn by output type, the same pitch as a flat board, players moved by hand, the match's plays as lists of clips with the provider's filters among them, and an annealing's search played step by step | `trackviz.viewer`, with the bodies and the ball in `.data`, the layers in `.layers`, a window's binary in `.pack` and the page in `.page` | built; the whole match, below |
| any tracking dataset kloppy reads, as the canonical tables and as a scene of them | `trackviz.io.kloppy` | built |

Data flows one way: provider files, then `io` into two canonical tables (`frames` and `players`),
then `cache` with `kinematics`, then pose, orientation, vision and the models, and finally the 2D
figure, the video or the 3D viewer. A model is computed once and drawn by all three.

**One layer, three renderers.** A layer is a function of the frame that returns geometry in pitch
metres, a style token and a provenance tag (measured, provider model, derived, estimated, moved).
The figure, the video and the 3D viewer draw the same geometry and compute nothing, so
`layers=[...]` means the same in all three. The catalogue of what the data can draw, field by
field, is `layers.md`.

## A new model is a plugin

If an open-source model appears tomorrow, its visual has to be a few lines in a package of its own,
not a change here. The design that makes that true, principle by principle:

- **One job each.** A layer computes, a renderer draws, the theme styles; none does another's work.
- **Open to new models, closed to edits.** A layer returns one of six output types: a value per
  player, a value per pair of players, a surface, a value per frame, paths, or marks tied to
  events (lines, hulls, labels). Renderers know only those six ("Drawn by output type" below), so
  a new model adds a layer and touches no renderer.
- **Any layer that returns a type draws as that type**, whoever wrote it.
- **Small interfaces.** A layer declares its name, its citation, licence and verdict, its
  provenance, whether it recomputes on a moved frame, and one method from the frame's context to
  its output. One that recomputes only in part also says what it leaves out of a moved frame
  and what it is credited for there (`absent`, `credit_on`), and one read as a whole, which a
  choice of players would misread, says so (`whole`, "Who is drawn" below). A map says the span
  it covers at the frame and what it counts (`trackviz.maps.Map`, `stretch` and `definition`).
  Nothing about video or 3D.
- **A card per layer.** A layer also names the tests that pin its numbers to its paper, its
  reference implementation or the provider's own values (`pinned_by`); with its citation,
  licence and verdict they are its validation card. A layer shipped here is refused without one,
  a plugin may carry none, and `python -m trackviz.layers` prints every registered layer's.
- **Renderers depend on the output types, never on a model**, and the theme is passed in, never
  imported by a layer.
- **Plugins through entry points.** Layers register under a name, and another package declares its
  own under the entry-point group `trackviz.layers` in its `pyproject.toml`; trackviz finds it at
  run time, the standard Python plugin mechanism.
- **Thin wrappers.** A WRAP layer converts the canonical tables into its library's input, and the
  library's output into one of the six types. Nothing else.

`trackviz.layers` is this design: the `Layer` class, the six output types, `run`, which hides a
layer that does not recompute on a moved frame and tags the rest, and the registry that reads the
entry-point group. Its test installs a toy model from outside the package and runs it through the
registry; drawing it in the figure, the video and the 3D export without a line of trackviz changed
is the test the renderers add, as `tests/test_paths.py` does for paths in the figure and
`tests/test_viewer.py` for the toy model packed for the 3D page.
`trackviz.viz.canvas.figure` draws any layers at a frame by what they return, so a plugin's figure
is the package's standard one. The test case is `tests/plugins/xregain`, a toy xRegain in a
package of its own that rebuilds Performance Insights 26's "Why the counter-press failed":
`tests/test_layers.py` installs it as pip would, finds it by the entry point its `pyproject.toml`
declares and draws it, its ghost positions as tiles sized by a second value in a two-sided field
by meaning, the ideal one a star. It is a test case, not a model of the package.

## Provider-agnostic: SkillCorner in full, other providers through kloppy

The canonical tables are defined in `trackviz.io`. What changes from provider to provider, and has
to be carried rather than assumed:

- **frame rate**: 10 fps here, 25 elsewhere;
- **coordinates**: metres from the centre spot in the provider's own orientation, with the side
  each team attacks as per-period metadata;
- **pitch size**: per match, never a constant;
- **ball height**: present in every tracked frame here, absent in most feeds;
- **the player in possession**: SkillCorner gives it, kloppy's SkillCorner path keeps only the team;
- **event coordinates**: SkillCorner mirrors each row for its own team, by a half-turn that
  negates both coordinates.

**What another provider brings through kloppy** [kloppy's source, read at 3.19.1]. kloppy's `Frame`
carries the ball as a 3D point, the ball's state, the team in possession and, per player, the
position with speed and distance where the provider gives them. It carries no skeletal pose, no
player in possession and no dynamic events. Its tracking readers cover Hawk-Eye, Metrica, PFF,
Second Spectrum, Signality, SkillCorner, Sportec, Stats Perform and Tracab; its event readers
StatsBomb, Wyscout, Opta and Stats Perform, Sportec, Metrica, DataFactory and Impect. So a layer
drawn from positions travels to any of them; a layer drawn from SkillCorner's dynamic events or its
pose does not, and another provider's events have to be synchronised to the tracking first.

`trackviz.io.kloppy` turns a kloppy tracking dataset into the canonical tables (`tables`) and
into a scene that serves its frames with the velocities the cache derives (`scene`). It brings
any coordinate system to metres from the centre spot, reads the dataset's orientation into the
sheet's side per period, turning one that follows the ball to the home team attacking left to
right, rebuilds the match clock from kloppy's clock per period, keeps the provider's ids, and
leaves the player in possession empty. A scene of it has no events, phases or timeline, so the
layers drawn from positions are the ones it serves: the movement, the Voronoi regions, pitch
control, and those that take the team to read as a keyword, the block, the accessible space and
its cover shadows. A dataset loaded at a fraction of its frames gives its tables and no scene,
since a velocity is derived over frames one id apart. A scene's figure carries the teams and the
date as chips, with no competition, round or score, and the package's default kits
(`trackviz.kitcolours.defaults`) unless kits are given, a default chosen apart from the layers'
colours and from the kit the other team does have.

The Cup's rules allow no data but SkillCorner's, so the reader is validated on the open data's
matches, read through kloppy's own SkillCorner reader against `trackviz.io.skillcorner`, and another
provider's sample enters, tests included, only with the organisers' written OK. On every match the
frames and the players are the native reader's row for row and bit for bit, with the pitch, the ids
and the side per period, which kloppy infers from where the players stand; other coordinate systems
and orientations, kloppy's own transforms of the first minute of one of those matches, come back the
same to a float's rounding (`tests/test_io_kloppy.py`). What differs is the player in possession,
which kloppy does not keep, and the roster's own words: each player's first and last frame are the
tracking's, inside the sheet's, his short name his last name, and his position kloppy's code. Two
things of a figure still name this provider on another's data, both keywords: the movement layer's
credit, and the theme's.

**The Common Data Format** is the published standard these tables sit closest to (Anzer et al.,
arXiv:2505.15820): tracking as JSON lines with the ball's height, the home team attacking left to
right all match, the direction of play per period in the meta file, and skeletal data as landmarks
marked detected or inferred under a glTF 2.0 hierarchy. kloppy 3.19.1 reads and writes none of it.
The canonical tables carry CDF's field names, flattened with an underscore (`ball_x`,
`ball_poss_team_id`, `play_direction`), and keep the provider's values where CDF enumerates
differently; the writer and readers come in the future delivery.

## Ready for more data

Finalists may receive more SkillCorner data for the A-League 2024/25, under a EULA, between
8 January and the final, by the Cup's rules. Taking it in has to be a rerun, not a change of code,
and `python rebuild.py` at the repository's root is that rerun. From whatever matches sit under
`matches/` it rebuilds the per-match cache and the formations, refits the location xG, the scale of
the passing options' lanes, the marking model and the floors of the marking and pressing lanes,
writes the audits again, runs the contract's tests and draws the README's two figures. Each stage
runs in a process of its own under a memory cap, with as many workers as its peak per worker fits
under it; a stage that fails is counted, the next one runs, and the summary names it. `--root`
points the command at another copy of the data and `--out` writes the audits and the figures
elsewhere. On the open data, from a clean checkout with an empty `derived/`, each table it writes
that the cache already held comes out byte for byte, the two refits are added, and the audits and
the figures are git's. On a root of the two pose matches alone the contract's tests fail where the
data differs from the release and every other stage runs. The body pose's joints are built on first
use, as they are read. The bodies the 3D viewer fits are not: a pose match's take hours on a
graphics card, so the command leaves them, and their extents, which the 2D offside layer reads, are
stamped with the tracking and the pose they were built from; once either changes, the layer reads
the tracked points until the match is built again.

- **Nothing in `src/` names a match or counts them.** The reader lists whatever folders sit under
  `matches/`, the cache builds one parquet per match, pitch size and attacking sides come from each
  match sheet, and the pose matches are the manifest's plus any archive dropped into
  `bodypose/raw/` (tested).
- **The audits describe whatever is on disk**, and say how many matches they counted.
- **The contract's tests pin this release on purpose.** With new data they fail where the data
  changed, the command carries on past them and names them at the end, and each failure names the
  assumption the new data breaks, so the code that leans on it is checked before the assertion moves
  (`tests/test_data_contract.py`).
- **Models fitted here are refitted over whatever matches exist, their parameters and not their
  methods.** The location xG refits itself whenever the files it read change (`trackviz.xg`). The
  marking model is refitted by `research/checks/marking.py`, its preregistered measure printed
  beside the fit, and the floors of the marking and pressing lanes by
  `research/checks/lane_floors.py` over every match, an exploratory criterion. Both are written
  under the data's `derived/` (`trackviz.refits`), the marking fit to the digits its measure prints,
  and a layer reads them there and its shipped values where they are missing. A refit that fails its
  own rule, the sheet's interval reaching 0 or no floor of the grid meeting its criterion, is not
  written, so the layer keeps the fit it had and the command counts the stage as failed. A
  comparison that chose a method, the smoothing, the strides or the xG that fills V(x), stays as its
  sheet left it.
- **If the data arrives in the layout of SkillCorner's API** rather than the open data's, the
  reader takes a second entry point; the author's earlier code, xTR, already reads that layout
  (`LICENSE.md`, "Prior work").

## The visual grammar

The rules of colour, type, titles, marks and tables below answer to the base of data-visualisation
practice, each with its source where it is stated, and `research/checks/design_audit.py` measures
them on the figures, its output saved beside it (`research/checks/design_audit.txt`); the figure's
conventions, its alignment and its theming come from the earlier kits, the viewer and mplsoccer, as
each says.

**One palette, every renderer.** `trackviz.style` holds every colour by what it is for: the surfaces
(stage, panels, chips, ink, rules, the 3D turf) and the layers' colours by what they mean, four
meanings for every layer, so every figure speaks with the same few colours, green what a team can
reach or keep, red what is dangerous or bad, one blue for what a model points at without taking a
side (the passing options, the line breaks, the offside line and the vision), and the mode's ink for
what takes no side at all. Colours that match what they stand for are read faster (Lin et al. 2013),
and red for bad and green for good are learned ones (Muth 2018). A layer's output names a role as
its style token and draws in its meaning's colour, so the pressure, the dangerous space, OBSO and
the attackers in an offside position share the red, and two layers that mean different things never
share a colour. The figure, the video and the 3D viewer read the same palette, the viewer's `:root`
written from it, a token per role, and the goalkeepers stand apart from its colours. Two presets
ship, each dark and light: trackviz, SkillCorner's green as the Cup's own page names it, a red that
holds 3:1 on white and 4.5:1 under black words, and a vivid blue in PySport's family, chosen among
four candidates measured on white, black and the turf and for colour-blind readers
(`research/checks/palette_candidates.py`); and skillcorner, steps of the provider's documented brand
palette (skillcornerviz, MIT), for figures that sit beside the provider's own. Any colour is a
parameter, so a club swaps all four for its own, and a palette the check rejects is used with a
warning that names the failing pairs. A layer drawn per player in the kits, as the movement is,
names the style `kit` instead of a role: its colours come from each match sheet, as the tokens' do,
cased where they do not hold 3:1, and the check does not see them.

**Colour is checked, not chosen by eye.** Any layers can be combined, so any two meanings stay apart
by an OKLab ΔE × 100 of 8 for protan and deutan readers, simulated by Machado et al. 2009 at
severity 1, and by 15 in normal vision (`style.check`). The thresholds are a dataviz palette
validator's, calibrated to that simulation, a practice and not a published source;
`tests/test_style.py` pins `style.delta_e` to two of its readings, and
`research/checks/palette_cvd.py` draws the layers as each reader sees them. A layer keeps one colour
in the dark and the light mode: a mark under WCAG 2.1's 3:1 for graphical objects on its surface, as
most layers are on the turf, carries a casing in the grey 25 or 950 that reads (`style.casing`). No
colour holds 3:1 alone on white, on black and on the turf, a green of middle lightness, so each
takes its casing on one of them: the green on white, the red and the blue on the turf. The check
reads every meaning on the stage, the panels and the turf in either mode, and reports how far each
stands from the turf for a colour-blind reader, which a field on it, uncased, has to show: the red
is the closest, 6.4 apart for a protan reader in trackviz and 5.8 in skillcorner, under the check's
8, so the check warns of it. A lighter red that still holds 3:1 on white, #f66377, stands 8.7 apart,
and the palette keeps the red of every candidate, set by eye. Colour alone never separates the
pressure red from the turf, so Pressing Intensity carries a second cue, a shape: a ring round each
attacker under pressure, as wide as the pressure on him and cased where its red falls under 3:1, as
it does on the turf, its figures in the table beside the pitch. Its lanes, translucent as the
viewer's, are cased round the outside at their own opacity wherever at full strength they fall under
3:1, on the turf and on two of the four presets' stages, as any lane is (`trackviz.viz.per_pair`;
`research/checks/design_audit.py`, M9). A passing option's edges carry a second cue too: the OKLab
distance of 20.9 between the safest's green and the most dangerous's red for a deutan reader holds
for large patches, and at the edges' 1.2 pt Szafir's (2018) model of colour difference by mark size
leaves them 1.65 just-noticeable differences apart at most (`research/checks/design_audit.py`, M7).
So each edge is named in the legend, "Safest" and "Most dangerous", as an offside position is; the
pitch keeps the model's marks alone, and the words by the receiver and over the attacker's red ring,
which WCAG 2.1 asks wherever a reader has to tell one colour from another (SC 1.4.1), are drawn when
the figure asks for them (`tags=`). Machado's model is not meant for tritanopia, so the tritan
reading is reported and never decides.

**One layer at full strength.** When layers combine, one is drawn at full strength and the others
in the theme's muted palette (`Theme.muted`, `style.muted`): every colour, the kits' and Crameri's
included, halfway to the stage along a straight line in OKLab, and no casing, so they recede. A
muted layer gives up contrast by design, 10 of the 16 muted colours of the four presets falling
under 3:1 on their stage, and it can come close to the main one's colour for a colour-blind reader:
a full red over the muted ink is 3.2 apart in the trackviz dark preset and 3.6 in its light one, and
over the muted green 5.3 in the dark one, all under the check's floor of 6
(`research/checks/palette_cvd.py`), while each colour stands 8 or more from itself muted, which is
what tells apart two layers of one meaning. So the second cue that the dataviz validator and WCAG
1.4.1 ask of colours this close is the kind of mark: a combination pairs one field with lanes, rings
or lines, never two fields, and every pair under the floor is then a line, a ring or a lane against
a field, or a field against a field, which the rule leaves out. One colour leading and the rest
receding is Wilke's (2019, ch. 4) rule for an accent: the base colours must not compete with it.

**Colour follows the quantity.** Diverging for a two-team surface: one team's colour below the
middle and the other's above, both moved to one OKLCh lightness so neither kit looks stronger, and
Crameri's berlin (dark) or vik (light) where the kits are too grey, too close or too faint to carry
it. Diverging too for a two-sided quantity that is not two teams, one that raises or lowers
something: each side in the colour of the role it names by meaning (`style="danger|safe"`), as the
palette has them, since red and green moved to one lightness fall together for a colour-blind
reader, the stronger side held back toward the other's strength only while the two ends stay 8
apart for a protan and a deutan reader (`style.CVD_TARGET`). Sequential for a one-team or
one-layer quantity, in the layer's colour, the vision field in the blue; a field that is not a
share, one weighed by an xG, reaches full strength at a top of its own, the 99th percentile of its
values above 0 (`Surface.vmax`). Either way the opacity rises with
the value, so where a field says nothing the pitch shows through. A field that ends somewhere, the
vision field at the edges of the player's view, has no value past them and a floor inside them
(`Surface.floor`, 30% of its strength for the vision), so what he sees little of reads apart from
what he does not see, and what the others hide of it (`Surface.shade`) is cut out of the field,
the pitch showing through, as its author's own figures draw it, or by keyword drawn under it in
the red of what is bad, a grey or a colour of one's own, with its key
(`research/checks/vision_shade.py`). The opacity rises in steps that look
the same over what the field sits on (`style.even`): Crameri et al. (2020) ask a map for even
steps of CIEDE2000, which their own maps keep to a coefficient of variation of 0.02 to 0.18
(`research/checks/design_audit.py`, M1). More reads as more opaque on
either background, which readers take as more on both (Schloss et al. 2019). No jet, no rainbow
(Crameri et al. 2020; Liu & Heer 2018). In the 3D viewer no layer is white but those that take no
side, the runs and the cover shadow, and none turf green.

**Type.** Chakra Petch for display and Inter for text, both shipped under the SIL Open Font License
and registered with matplotlib only when a figure is drawn. The scale is the viewer's: title, label,
chip, body, value and caption, each sized against the page's 13 px body and set in a figure against
the theme's body size (`style.TYPE`), 11 pt by default, at which a label's and a caption's x-height
reach 0.2 degrees seen from 50 cm at the figure's own size, the critical print size of Legge &
Bigelow (2011). The tags and the shirt numbers, sized in metres with the tokens, stay under it,
short words that Legge and Bigelow find read more slowly there and acceptable in short texts. A
tag's words are black or white, whichever reads on its colour, at 4.5:1 or more on every meaning
(WCAG 2.1, SC 1.4.3), and a word on the pitch sits on a halo the ink reads on, its background for
that ratio (`players.word`). A table's figures are tabular, each digit as wide as the widest (Muth
2022; `furniture.tabular`), since Inter's are not and matplotlib does not apply a font's tnum. The
skillcorner preset sets titles in italics and prefers SkillCorner's Shentox where it is installed,
since its licence keeps it out of the package. The families and the slant are keywords:
`style.palette` and `Theme.preset` take `display=` and `text=`, one family or several in order of
preference, and `title_italic=`, each the preset's own when left out; a font file of one's own
registers with the theme (`fonts=`), so those keywords can name its family. A medium sets the body
(`Theme.context`): "notebook" the size measured above, "paper", "talk" and "poster" scaled from it
(`theme.CONTEXTS`), and the column beside the pitch widens with the type.

**Dashed means not real, and nothing else.** A quantity that is estimated (orientation from
velocity, a body with no pose) or a player who has been moved is drawn dashed, with the legend
saying so in words; a body in 3D with no pose is drawn grey, with an optional dashed ring under it
and "imputed" by its name. A measurement is crisp and solid. A failed pass is encoded some other
way, so each mark keeps one meaning. The provider's detection flag and the broadcast camera's
footprint are never drawn. Two levels and a word, never a blur over the mark, as readers take them
(Fygenson et al. 2026). A moved player's token is edged in the theme's dashes, in the ink over the
stage's colour so they read on any shirt, and a dot in his team's colour on the spot he really stood
on is joined to him by a dashed line (`trackviz.viz.players`, `trackviz.whatif.origins`). A field
has no outline to dash, so on a moved frame the tokens and the legend's last group, "Moved players",
are what say it, and the legend lists over it what the frame does not offer. The title and the
caption name only what that frame draws.

**Titles say what the picture shows.** Each layer gives a standard title, the football name of what
its figure shows in the words a coach or the provider uses ("Space each team controls" rather than
"Pitch control", "Off-ball runs", "Cover shadows", "Who marks whom"), with no method and no
parameter, as Caut et al. (2025) put a model's numbers into the words of the game before any text
is written from them; never the model's name, which the caption carries with its source. A frame
where the layer has nothing to draw is titled by why, with the same name ("No off-ball runs at
this moment"). Any title is a parameter that wins over it (`Layer.title`). A neutral title by
default, since a slanted one moves what readers take from the same chart (Kong et al. 2018), and
the claim left to whoever writes the figure. The caption names the model in plain words, "Pitch
control by databallpy", each layer's credit when no caption is written (`Layer.credit`,
`canvas(layers=...)`), never an author and a year: professionals value a figure they can trace to
its source and its transformations (Kennedy et al. 2016), and coaching staff are frustrated by
metrics whose making they cannot see (Brewer et al. 2025).

**Drawn by output type.** What a model hands back decides how it is drawn, not which model it is:
a value per player is a ring round the player, where the carrier's ring sits and outside it on the
carrier, a number's widening with its share of the largest, or of a top the layer sets, as a
probability's 1 (`PerPlayer.vmax`), or a word over the player (`trackviz.viz.per_player`), a value
per pair a lane from one player to the other, as the viewer draws a passing option, as wide as its
value and as solid as its strength, with its edges (`trackviz.viz.per_pair`), a surface a smoothed
field in the colour of what it means, its value setting its opacity in even steps, or with a second
value per cell tiles whose area is that value, opaque over what takes no side four fifths of the
way to the stage, where a faint tint keeps its hue (`trackviz.viz.surface`), a value per frame a
curve on the timeline, a strip under the pitch over the 10 s before the frame and the 5 s after it,
solid to the frame and faded after it, with the team on the ball as a bar in its shirt, a figure
that draws it taking the column beside the pitch (`trackviz.viz.timeline`; it marks a preset's
events, and over the frame's half the goals), a path a trail (faded when it is the future), each of
a player's several paths its own where the points name them, a map's runs say (`Paths.keys`),
marks polygons filled and edged, lines, arrows that end in the velocity's arrow, dots, stars of a
dot's area, discs as wide as a token holding a number and words (`trackviz.viz.marks`), a label on
an event a word in the event strip. An output that counts its events, a map's, is keyed by the
count in a disc of its colour (`Output.count`). The values a layer offers per player or per pair,
its output's table, go off the pitch so the pitch keeps the rings and the lanes: a table in the
column beside it, a row per player, or per pair keyed by the second player, by his token as the
pitch draws it, whose columns, rows, order and bold cells are each a keyword, the highest of each
column in bold unless asked otherwise (`per_player.panel`, `per_pair.panel`), under a key of what a
ring's or a lane's width stands for and what its edges mean, the layer's samples (`PerPlayer.key`,
`PerPair.key`), since every mark that carries a value is labelled (Muth 2017); its numbers set
right on one edge, as many decimals down a column and no rules between the rows (Wilke 2019, ch.
22), each column centred under its header (`Legend.table`). Asked for (`tags=`), a layer's word on
the pitch is a tag as the viewer's: a box in the colour of what it names, the layer's or, on a lane
with one edge, that edge's, with its text, as written, in the ink that reads on it
(`trackviz.viz.furniture.tag`), set by its player where that spot is inside the pitch and off every
player and every other word, else further out with a leader to him (`furniture.tags`). A path is
the viewer's comet in every renderer, its measures in `trackviz.style` (`COMET_M` and the rest), a
few paths that are the figure's point, a player's runs, drawn bold (`style.BOLD`), and a point that
carries a velocity gets an arrow; a 2D token is far wider than the viewer's body, so in 2D the
comet's profile ends where the path meets the token (`trackviz.viz.paths`), and on a map, where no
token stands, at its end. A new model, a deep one included, plugs in by what it returns.

**Who is drawn.** Any layer, the package's or a plugin's, is drawn for every player, one team, one
player or several, the same way in the figure, the video and the 3D page (`trackviz.viz.who`,
`canvas.figure(who=..., ends=...)`), for a reading of one player or of one team and not of the whole
side. The choice reads the output type and nothing else, so a plugin's layer takes it as the
package's do. A ring, a word and a path go by their player, a lane by either of its ends, or only by
the one `ends` names, "from" the player who acts (the marker, the presser, the passer) or "to" the
other, and a mark by its team, one with no team and a moved player's dot and dashed line drawn
whoever is chosen. A field is the model's and no one player's, so it stays as the model gives it, of
the team on the ball, as do a value per frame and a layer that declares itself whole
(`Layer.whole`), Law 11's reading among them, where the line, the defender who sets it and every
attacker past it read as one. The model runs on all 22 players and the choice hides what the others
draw. A number's ring keeps its share of the largest on the frame, chosen or not, a passing option
keeps its edge as the safest or the most dangerous of all of them, and the keys stay those of the
whole output, while the table's rows, the words on the pitch and a map's counts follow the choice.
The legend says it under "Drawn for", the team's name or each player's number and name, with the
lanes `ends` keeps. On the 3D page a press on a player, on the pitch or in the list of the window's
22, follows him, and another lets him go, so several are picked with one gesture; everyone and each
team are shortcuts and the lanes' end is a switch, and the page's own passing options, pressure and
runs follow the same rules. The vision and the player's view are the last one's picked.

**A map covers a span.** Many events of a match, a team or a player go into one figure over a
stretch of it, in the flow of Opta Analyst's and SkillCorner's own maps (`trackviz.maps`;
`layers.md`, "Event maps"). A span has no one frame's positions to stand the players on, so a
map's figure draws none, nor the ball, nor the carrier's ring, and its paths run to their ends, past
the span's last frame too. The header keeps the layout every figure has, the span's words taking
the clock's place in the score bug and the score at the span's end. The legend keys what a map
counts, its runs, its line-breaking passes or its presses, by how many it draws, in a disc of its
output's colour, and the move and the zones by what they draw, as their references key them; the
way the team in focus attacks comes last, that team turned to attack left to right on every map,
as the references set it. The caption says what the map counts before the credits, where the
references write a definition under their legend. A map draws alone or beside maps of its span,
never beside a layer of one frame, whose picture is of one moment, and neither the video nor the 3D
page draws one. What goes off the pitch, the bars, tables and scatter plots of a season's
aggregates, stays out of the package: other libraries draw it.

**Figure conventions carried from the previous kits.** Geometry in inches rather than display
pixels, so corner radii stay round at any dpi; `savefig.bbox = None`, so the PNG matches the figure
size; every figure at a fixed size, so it goes into a slide or a page as it is: 16:9 or 4:3,
PowerPoint's two slides at 7.5 in tall, the one the pitch fills more, or one of one's own
(`size=`), a paper's say, the pitch as large as the frame lets it be and never stretched;
mplsoccer's `skillcorner` pitch at each match's own size, whose markings are fixed by the laws of
the game and do not scale with it, its lines 12 cm wide at the figure's scale, as the viewer draws
them, in the palette's `lines` and the theme's `lines_alpha` when given. A box of one's own
(`window=`) lies in the box the whole pitch would take, as large as its aspect lets it and centred
in it, everything lining up on the whole pitch; a half stands upright, its goal on top, as a set
piece is drawn: the frame and each output turn for the drawing alone, and the models run on the
frame as tracked (`trackviz.viz.turn`; `vertical=` lays a half down or stands any view up). A word
or a mark past a window's edge is cut there. The provider's channels and thirds
are an option (`grid=`): the channels split at the goal area's and the penalty area's sides and the
thirds at a sixth of the length, where `research/checks/channels_thirds.py` finds the provider's
labels split, drawn at half the lines' opacity so they read as a guide. The header's proportions
are the viewer's: chips sized from its CSS, the logo's ink 1.5 times the title, any glow round it
drawn beyond that, and a skillcorner chip cut at the corner as the provider's own are. Chips are
set as vector paths with the viewer's letter spacing, which matplotlib's text lacks.

**A flat pitch, the legend by what it holds.** The standard figure sits on a flat pitch, dark or
light, where a surface reads, a background very dark or very light as Muth (2022) asks of one; the
turf is an option in either mode, of middle lightness and full colour (L* 48, chroma 47), and on it
a red or a blue field changes little in lightness; a word on it is set in the light grey on the dark
stripe in either mode (`viz.players.word`). Its legend, drawn by `canvas.figure`, is a band under
the pitch where its keys fit one row: groups of keys in a row, each group's heading over its first
key, each key with its words beside it, a colour bar with a team at each end, and last the carrier's
ring, "On the ball", on a frame that has one. A table of values, keys past that row, or a title the
band leaves no room for take a column beside the pitch instead, which reaches the frame's right
margin; there a key's words that do not fit break onto even lines. With the band, or no legend
(`legend=False`), the figure is 4:3, which leaves the pitch the most of it; with the column it is
16:9 for the whole pitch and 4:3 for an upright half, whichever the pitch fills more, and a table
too wide or too long for its column takes the other size; one too long for both lists its first
rows, as it sorts them, and under them how many it leaves out. `legend="bottom"` or `"side"` fixes
where it goes, a band asked for taking a second row and past that an error that asks for the column.
A title or a band that would leave the pitch less than `MIN_PITCH` of the figure's height fails,
naming what to shorten. What a key cannot say goes in a line of words with no key (`Legend.note`),
its value set right on the column's edge. A figure's own notes (`notes=`) go there, as do a
suggestion's objective on the frame as it was and with the suggestion, and what a moved frame lacks.
A table's token is the pitch's own and nine tenths of its row at the most, so in a window, where the
pitch's token outgrows the row, the rows do not run into each other.

**Everything lines up on the pitch as the eye sees it.** The flat pitch's lines, or the turf's
edge: the title, the chips, the score under them and the caption start on its left edge, and the
chips' row and the score's share one width, the narrower stretched to the wider. The title stops
where the logo starts, on as many even lines as it needs, and the header grows for them; the
caption stops where the credit starts, the same way, its last line on the credit's baseline. The
legend's band keeps GAP_IN from the pitch's bottom edge, or from the last an upright half shows
past the halfway line, as the timeline's strip does, starts on its left edge and never passes its
right, and the logo and the credit end on its right edge; a legend beside the pitch tops its
top edge and ends on the figure's right one, and the logo's ink and the credit start where its text
starts. The logo's ink tops the title's capitals, so it sits boxed in the top right corner, its
glow drawn beyond it (`furniture.header`, `furniture.logo_left`). Text is placed by its ink, not
by matplotlib's box, which carries side bearings and room for accents, and drawn unhinted so it
lands where it was measured at any size and dpi (`Theme.rcparams`, which `Canvas.save` draws in); a
player's number by the ink of its digits, centred on the token, and drawn with it, so a token
over another hides that one's number too. The header is as tall as what it holds, one margin
frames all four sides, what the frame leaves over going to the column or round the whole, centred,
and the gaps between blocks are xTR's; a crest of one's own takes the
header's left and moves the title along, and the logo is the theme's, any image. A test reads all
of it off the rendered pixels (`tests/test_canvas.py`).

**Theming never mutates global state at import.** mplsoccer reads rcParams when it draws and never
sets them, so a user's style sheet wins without touching code; the package follows that pattern with
a `Theme` passed per call or through a context manager, and ships its fonts (OFL) instead of
downloading them at run time. A theme is also read from TOML files, a club's and then a figure's,
each over the one before (`Theme.load`), and takes matplotlib settings of one's own over its own
(`rc=`). Importing `trackviz.style` loads neither matplotlib nor cmcrameri (tested).

**Video** is a passage of a match, or an annealing's search step by step, as an mp4 of the standard
figure (`trackviz.viz.video`). The models run on the tracking's own frames, ten a second, and on
nothing else. The video plays at 30, and the two frames it draws between two tracked ones carry the
players and the ball along a straight line and each layer's outputs from one frame to the next by
output type, for display only, which the caption states when asked (`note=True`). A mark is carried
only where it is the same mark on the next frame, the nearest by its centre with its points in the
same order (`video.follows`), and held otherwise: the Voronoi cells come in no fixed order, and
joined point by point one player's cell morphed into another's. Every frame is `canvas.figure` with
one size, one legend place, one title, one caption and one timeline for the whole clip, so nothing
jumps from one frame to the next, the title and the caption read off the first frame the layers draw
on, and the size and the legend's place settled on the frame whose tables run longest, so a table
that grows along the clip stays in one column, and on a frame whose table no column holds it lists
what fits. The strip spans the passage and its rule moves with the clock, the carrier's ring and a
search's moved players are keyed throughout, and a top the layer sets frame by frame, dangerous
space's, OBSO's or a number's ring's, is held at the clip's largest, so a value keeps its colour and
its width and a frame can draw fainter than its figure alone. Otherwise a tracked frame of the video
is its figure pixel for pixel, a preset's included (`tests/test_video.py`). What happened next, such
as a run about to start, is drawn faded so past and future read apart. The frames are drawn in
parallel, each process under 1 GiB on the clip measured, and written through ffmpeg with libx264 at
crf 18, yuv420p and even dimensions, on the CPU, since drawing takes nearly all the time and
encoding a few percent. Each field is drawn as its model gives it and smoothed in time only when
asked (`smooth=`). Stein et al. 2018's free spaces flickered when recomputed for every frame of the
broadcast, and the authors proposed ten updates a second, cutting the margins that change fast, or
smoothing the transitions. On one passage at the tracking's ten a second,
`research/checks/video_flicker.py` counts the cells that flicker on a frame, at the 95th percentile
of its frames: under 1% for pitch control and OBSO, for dangerous space 7.8% on the dark stage and
6.7% on the light one with its own top and 2.6% and 2.2% with the clip's, 15 to 20% for accessible
space and 23 to 31% for the vision, and none of the smoothings it tries brings those two under 1%
without drawing on a tracked frame a field 1.3 to 7.4 CIEDE2000 units from the model's. The vision's
own observer, the carrier or else the player nearest the ball, changes 19 times in that passage's
15 s, so a clip of the vision is drawn from a named player (`player=`). `research/checks/tour.py`
plays every registered layer of one frame in turn on a stretch where it has something to show, as it
ships and under two settings named on screen, one of its own keywords and one of the figure's or the
theme's, each replaying the same stretch, for a reader to close each layer. The 3D page gives the
reader the camera and the clock: six views, a free one among them, play and pause, a frame at a time
and three speeds, as Wilke (2019, ch. 26) and Kennedy et al. (2016) ask of a 3D view and Franconeri
et al. (2021) of an animation.

## The 3D viewer

**One engine.** Python computes everything: the bodies, the ball, the models, moved players, the
annealing. `python -m trackviz.viewer MATCH FIRST LAST --out page.html` writes a static export,
the package's three.js page with a window's data inlined, which shares a view without a server;
a whole match goes window by window beside its page. Each layer runs once on each tracked frame
of the window, as the video runs it, and travels in the window's binary by its output type, with
the 2D renderers' colours and widths (`trackviz.viewer.layers`), so the page computes no colour and
joins two tracked frames on a straight line, as the video does. It works out three models itself,
each a port read against the package's own, the vision, which follows whoever is picked
(`prototypes/viewer3d/check_vision.py`), and, on a frame its reader moves players on, the offside
line and the space closest to each player (`prototypes/viewer3d/check_moved.py`). A build runs the
layers in a process of their own while the card fits the window's bodies, and they come back the
same to the bit as in the build's own process (`tests/test_viewer.py`). Each layer runs on
its own defaults but OBSO, which draws nothing without an xG and has no one to give it one on the
page, so it runs on the package's location xG (`trackviz.xg`), the one the search's danger
objective reads, and its credit names it. A local server that hands frames as they are asked for
is the future delivery's (Scope).

**The panel.** Four tabs over the pitch, the layers, the players, the clips and the what if, and the
settings behind a gear, in a panel small enough to stay open beside the play, whose panes scroll and
which folds to its tabs. The layers go under what a coach looks at, space, passing, pressing,
defending, the runs and the team's shape, each by the football name of what it shows
(`trackviz.viewer.layers.PANEL`), with a plugin's last and by its own title. What is on the pitch
has its legend on the other side, with one line on what it shows, its key, its source and a button
to switch it off. Those names and lines travel in the page's index and not in the windows, so a word
changes without building one again.

Every layer is a switch, the provider's dynamic events and phases as much as the models, drawn at
any frame and from any camera, the player's view included, one a group and three at most, so the
picture stays readable, on the turf, among the lines, or on the players. The page draws five its own
way, the vision and the offside line off the bodies as
drawn and the passing options, the runs and the pressure off the provider's events with their cards,
and every other registered layer of one frame, a plugin's included, in the group its first output's
type gives, a field on the turf, marks among the lines and lanes, rings and paths on the players; a
map, drawn over a span, stays in 2D. The one switched on last leads and the others take their muted
colours, as a figure's secondary layers do. A filter over the events' flags can be saved as a
preset, and the provider's own compositions come as the first ones, credited: "stepping forward" or
"protecting the goal" are filters over flags this data carries, written out in the provider's
articles, built in `trackviz.presets`, drawn in 2D by `canvas.figure(preset=...)` and offered on the
page among its lists of clips, where picking one also keeps the layers to its events.

**Clips.** The page's index carries every dynamic event of the match that starts on a frame it
draws, with who, with whom, when and how it ended (`trackviz.viewer.page.event_list`), so a list
reaches a play in a window not opened yet, and says how many it leaves out where the tracking has no
player. A list goes by what the play is, the goals, the substitutions and each of the provider's
four types of event whole and by each of its subtypes, and by whose it is, its half and what came of
it. Pressing a play goes to it and plays it from a few seconds before to a few after, with the layer
that draws it switched on for its player alone, and what was on before comes back when the clip is
left. The ones kept, and any other moment of the match, play in a row with their notes and stay in
the reader's browser.

**The board.** One button turns the 3D view into a board seen from straight above, the same scene
with the same layers, each body a token in his shirt with his number, the ball and the rings at the
2D figures' sizes (`trackviz.viewer.layers.drawing`), zoomed with the wheel and dragged along. It is
drawn on the 2D figures' own pitches, black or white with the lines over the layers and the greys
of `trackviz.style`, unlit and with no tone mapping so a shirt is the colour a figure gives it, or
on the turf of the 3D. The 3D itself is drawn on the turf or on a black pitch at night, whose
markings and goals are the light in it and whose bodies are edged in their shirt's colour, and each
view keeps the pitch it was given.

**Broadcast football.** Played back, a clip has to pass for the match itself: the goal, the checks
that say whether a clip meets it and the route to it are in `render3d.md`. Sizes are real
throughout, so the broadcast camera, fixed on the halfway line and turning and zooming after the
ball, shows the picture television shows from there. Every trajectory is smoothed as far as it stays
true to the data, with the centred filter that drawing allows. Bodies and ball run on one clock at
25 fps, both from the tracking: the pose file's own ball and player positions are not the
tracking's, so each body is moved onto its tracked point and the ball is the tracking's, read
between its frames. That alone does not put the ball on the foot at most passes
(`research/checks/ball_at_the_feet.py`), so the ball takes its touches from the events: a pass, a
shot or a clearance on the frame and with the boot that swings fastest the way the ball leaves, a
reception where the tracking's ball comes nearest a boot, and at each the ball sits against the body
as drawn, a boot, the head at a header or the body at the ball's height, on the side its velocity
changes towards in the tracking; a change of the tracking's ball that no event lists is a contact of
the body nearest it (`render3d.md`, "The ball off the body"). Between two contacts it is one flight
a football can make, fitted to the tracking: gravity, drag and spin in the air, a bounce that takes
height and speed off it, a slide and a roll along the turf, kept clear of the bodies around it
(`trackviz.ball`). The page draws the ball from that flight's closed form, at match speed, and its
picture at two levels, a high one and a light one with fewer effects (`render3d.md`, "The picture,
as checks" and "One pipeline, two speeds").

**Avatars.** MHR, the Momentum Human Rig (Meta; Apache-2.0 code and assets), fitted to the 29
joints inside MHR's own joint limits and dressed as in FIFA's semi-automated offside replays: one
skinned body per player with the player's own skeleton proportions and one footballer's build, a
plain grey skin with no hair and no painted face, the same for every player, the team's kit
standing off the skin as cloth, with the number on the back and the chest and the name over it
on the back, and a goalkeeper in the colours furthest from both teams, the other keeper and
the layers, with padded gloves, a latex palm and a wrist strap, their volume riding the same
skinning only on the keepers' bodies (`trackviz.avatar`, `trackviz.kit`). MHR's non-linear pose
correctives travel as a basis and each body's codes, summed once per pose frame on the GPU, so the
page draws the same body the build reads. The feet are planted after the fit, since the pose's own
stance foot slides: soft contacts on the soles and inverse kinematics on the legs, after Tu et al.
2025 and GVHMR. A body's height comes from what it rests on, the pose's own being too noisy: it
stands on the turf by its boots, or by the knee or hip of one gone to ground (`Avatar.ground`), and
where no boot is in stance it rides the arc gravity gives a flight that long (`Avatar.flight`).
Round a kick the legs keep a shorter smoothing, no trunk turns faster from one frame to the next
than a body can, and where the joints cross a body's legs those rows are fitted once more with the
legs held apart. Where a player has no pose he is lent the joints of a measured body of the pose
matches that moved as the tracking moves him, matched frame by frame (`trackviz.strides`), fitted,
flown and planted after the measured bodies, over his own rows alone, grey and marked estimated; the
pose correctives' basis and their codes' scale are read off the measured bodies, so a measured body
is drawn the same to the bit with or without the lent ones beside it (`tests/test_avatar.py`). The
offside line and the ball's touches are read off these bodies as drawn.

**Without a GPU.** The viewer's builds take `--device cpu` and fit MHR's avatar on the processor,
with the package's own build of pymomentum, since pymomentum's CPU build fails to load MHR; that
path is tried with the card hidden, not on a machine with none. A clip built on the CPU and read
once passes the lines of `check_realism.py` that the GPU's passes but one, a kick whose boot is
0.2 m/s short of what its ball asks. A CPU build is not the GPU's body by body, a median 1.2 mm
and 4.5 cm at the 99th percentile apart, about as far as two CPU builds lie from each other, 6.0
cm, while two GPU builds give the same bodies to the bit, so the GPU's is the reference and the
one published
(`render3d.md`, "One pipeline, two speeds"). The offside line and the ball's touches are read
off the bodies of whichever build is drawn, and the page itself needs only WebGL; how smoothly
it runs on integrated graphics is unread (`render3d.md`, "The picture, as checks").

**The player's view.** For any player, picked on the pitch or from the list of the 22, the camera
sits at the avatar's eyes and looks where its head points, its pitch checked against the pose's
joints, with the player's own body left undrawn. The vision model is two-dimensional by its
author's own description, so the view shows which part of the ground fell inside the field of
view, drawn on the turf by a GPU port of `Vision.at`, read back against it
(`prototypes/viewer3d/check_vision.py`). It is extended in elevation, a change to the model declared
as one: a point with a height counts only between 75 degrees under and 60 over where the head
points, the field Spector (1990) gives the eyes, so the turf is a point at height 0 seen from the
eyes, and the legend says whether the ball is in view. The
2D layers give no height and read the plan. Scans are not counted and the head's stops are not read,
since on the 25 fps pose the head's fast turns and the stretches it holds still both follow running
speed (`research/checks/scan_thresholds.py`, `research/checks/head_stops.py`). Each passing option
is tested against the passer's field of view at the frame drawn, the passing moment included, and
only where the pose measures his head unless an estimated one is asked for (`trackviz.player_view`).

**A whole match in a browser** needs windowed streaming and binary transport: the build writes it
window by window, a gzipped binary each beside the page, which fetches each as the clock nears it,
and keeps each window's bodies' extents on the tracking, gathered at the end into the cache the 2D
offside layer reads (`trackviz.viewer.page`). On screen it is still 22 bodies at a time, as the
clip draws them, one by one on three.js's WebGL renderer, MHR's LOD 1 on its full rig. What a
window's build costs, stage by stage, is in `research/checks/window_profile.txt`.

## Moving players

An edited frame is a copy with a flag per moved player (`trackviz.whatif.move`), every moved
player drawn dashed. What can be recomputed on it is, and what cannot leaves it. A value
recomputes if its formula is known, if the provider's definition is written, or if it can be
derived from the data, and the rest, EPV first, is not offered on that frame (`layers.md`, "On a
moved frame"). `whatif.real` is the way back to the frame nobody moved.

The annealing optimises only what recomputes (`trackviz.annealing`). It is databallpy's,
extended through databallpy's own classes, with the objectives that recompute here, the limits as
constraints, and a subclass of its algorithm that scores the frame it starts from, judges a move
against the frame it stands on, scatters its first proposals over every player it may move and
records every step for the viewer (`tests/test_annealing.py` pins what the stock classes do, and
`research/checks/annealing.py` measures the search). The limits are the bounds Groom et al. 2026 put
on a step of their corner policy. A player ends at most 2 m along each axis from where he stood and
keeps the velocity he had, a speed he reached. Asked, his velocity is searched too, each component
within 2 m/s of his own and his speed under his cap, the physical aggregates' `psv99` where the
player has a row (the 99th percentile of the player's speeds between 15 and 40 km/h, below the true
peak, so the cap errs on the safe side; SkillCorner Open Data #1). The models on the interactive
path have to be cheap, because a suggestion on the dangerous space scores a few hundred frames, and
it takes seconds in one process (`research/checks/annealing.py --time`). The realism of what it
produces can be tested the way TacticAI does, with a classifier asked to tell real positions from
generated ones.

This has been done before, and the package claims only its drawing: Stein et al. 2019 moved players
by drag and drop and suggested positions that three experts judged, not always in agreement with
each other, and Peralta et al. 2020 found no optimisation criterion that beat standing still. A
suggestion is drawn as a suggestion, a moved frame with each player joined by a dashed line to the
dot of where he really stood and, in the legend, the objective on the frame as it was and with the
suggestion. At 2 m along each axis, 2.8 m at the most and a token 2.6 m wide, a path a player would
run is not told from that line, and any step of the search draws the same way (`Suggestion.at`). The
video plays the steps that improve it, 0.2 s each, the players on a straight line from one to the
next (`trackviz.viz.video.search`), and the 3D page plays the same steps on the frame it ran on
(`python -m trackviz.viewer ... --suggest FRAME`): each moved player keeps the body he has on that
frame, carried whole, grey and ringed as an estimated body is, with a dot where he stood joined to
him by a dashed line, and only the objective's layer, run on each step, is drawn. It also offers how
many of the defence move and who, from a search for each set of up to three of the eleven
(`annealing.apart`), and a set keeps the best of its own search and of its subsets', since one more
player to move cannot make the best move worse and a search of its own could come out so.

On the page a player is moved by dragging him, on the board or in 3D with the what if open, on any
frame of the match, which it pauses on the tracked frame nearest the clock, and on from where a
search left him. He is marked as every moved player is, and every layer that recomputes in Python
follows him, with no server. The offside line, who is past it, the space closest to each player and
the vision are read by the page off what each window carries, every body's extent along the pitch
on every pose frame and who has the ball or played it last, whom Law 11 does not judge
(`trackviz.viewer.page.window_blob`). Every other layer runs as a port of its model in JavaScript
(`trackviz.viewer.ports`), inlined in the page, on the frame as `trackviz.viewer.moved` reads it
off the real one, the velocities, the tracking's ball and the cache's row order as float32 arrays
to the bit, the possession, the phase, the carrier and the live options as an entry per frame, and
each player where he stands, in the cache's float32 as `whatif.move` writes him. A port returns the
numbers its layer's outputs hold, the page packs them as the export packs a layer's, on the
window's colours, keys and held top, and draws them dashed. The ports run once a picture while a
player is dragged, and one that took longer than a picture lasts, the cover shadows' twelve sweeps
of accessible space say, waits for the drag to end. `prototypes/viewer3d/check_ports.py`
sets each port against its layer in node on eight ways of moving players on frames of both pose
matches, and `check_ports_page.py` does it in the page itself, the frame the ports read included.
A page built before the ports gets them from `python -m trackviz.viewer --page`, which makes the
inputs and the ports' constants again and fits nothing. Playing on, or a button, is the way back to
the real frame.

## Prior work, and how it enters

Piece by piece, with each origin and its licence, in `LICENSE.md`, "Prior work".

## Layout

The package's modules are the table in "Layers" above. Round them:

```
README.md                   what trackviz is, its two figures and how to run it
LICENSE.md                  MIT, every third-party notice, the logo out of the grant, and the prior
                            work
pyproject.toml              the package, its optional extras, pytest and ruff
zensical.toml               the documentation site's configuration
rebuild.py                  everything derived from the data, from whatever matches are there
src/trackviz/
  fonts/                    Chakra Petch and Inter, with their SIL Open Font Licences
  brand/                    the horizontal logo for dark and light figures
tests/                      a file per module, the data's contract, the list of what the public
                            repository carries, and without_extras.py, which runs the suite with
                            none of the optional extras
  plugins/xregain/          a toy model in a package of its own, drawn through its entry point
docs/
  your_model.md             the guide to a model of one's own
  architecture.md           this page
  layers.md                 every layer the data can draw, in 2D, video and 3D
  render3d.md               the 3D render's goal, the checks that read it and where the clip stands
  brand/                    the logo, SVG and PNG, for dark or light pages or on black or white
  figures/                  the README's two figures and the guide's one
  site/                     the documentation site, its pages and the script that gathers them from
                            here and the README, draws the gallery and builds it
  data_specs/               every field and how full it is (fields.md), the numbers measured on the
                            data (measured.md, sample_sizes.md), and the scripts that write them
  research/checks/          each model's validation, the reproductions of what other libraries do,
                            the audit of the figures, the README's figures, and the run of the
                            code the README and the guide print
  prototypes/viewer3d/      the clip of one goal the 3D viewer is checked on, and those checks
  prototypes/words/         a demo outside the package, a figure put into a football paragraph
```

## Extras and tests

`pip install -e ".[dev,models,kloppy,avatars]"` installs everything, and
`python -m pytest tests/ -q -n 2` runs the suite. A test skips where what it reads is missing, so
the suite also passes without the data, without the extras or without both, as the CI runs it.

| extra | brings | without it |
|---|---|---|
| `models` | databallpy, accessible-space and unravelsports | no pitch control, accessible or dangerous space, cover shadows, OBSO, Pressing Intensity, formations or annealing, and the passing options draw with `xc=False` |
| `kloppy` | kloppy | no formations, and no other provider's tracking |
| `avatars` | MHR, pymomentum and torch | no 3D page, which draws its default layers with `models` too, and the vision runs on numpy |
| `dev` | pytest, ruff, playwright and colour-science | no tests |
| `docs` | Zensical and mkdocstrings | no documentation site |

The first avatar fetches MHR's assets, 199 MB, into `~/.cache/trackviz`, and an mp4 needs ffmpeg on
the PATH.

## What the data forces on the code

- A per-match parquet cache before anything else.
- Drop frames without a period; a frame with a period carries all 22 players and the ball, or
  nothing.
- Treat the extrapolated file as complete, exact tracking. `is_detected` and `fully_extrapolated`
  are never read.
- Take each match's own pitch size; never clip positions to it.
- Un-mirror each event with its own `attacking_side` before placing it on the tracking: negate
  both coordinates for a team attacking right to left; an on-ball engagement follows the engaging
  team.
- Join the tracking to the sheet on `id`, never on `trackable_object`.
