---
hide:
  - navigation
---

# Gallery

This page shows an example of each layer and the code to draw it. Most of the examples use the same
moment, just before P. Klimala passes the ball to J. Lolley for the first goal of Sydney FC v
Adelaide United.

Run this code first.

```python
from trackviz import layers
from trackviz.scene import Scene
from trackviz.viz import Theme, canvas

scene = Scene.load(1996435)
moment = 21268
```

## Passing

### Passing options

The passing options of the player on the ball, from SkillCorner's data. The width of each lane is
the xThreat of the option and its opacity the xPass. The option with the highest xPass has a green
border and the one with the highest xThreat a red border. The table also includes the expected
completion (xC) from accessible-space.

```python
canvas.figure(scene, moment, [layers.get("passing_options")]).save("passing_options.png")
```

![Passing options](gallery/passing_options.png)

### Passing options in view

How well the passer can see each option, computed with the field of view model. Thicker rings are
options that are easier to see.

```python
canvas.figure(scene, moment, [layers.get("options_in_view")]).save("options_in_view.png")
```

![Passing options in view](gallery/options_in_view.png)

### Line-breaking options

The passing options that break a defensive line, either through it or around it.

```python
canvas.figure(scene, 790, [layers.get("pass_lines")]).save("pass_lines.png")
```

![Line-breaking options](gallery/pass_lines.png)

### Field of view

The field of view of the player on the ball, based on the model by Bekkers. The areas hidden by
other players are removed. The head direction is measured with the body pose data.

```python
canvas.figure(scene, moment, [layers.get("vision")]).save("vision.png")
```

![Field of view](gallery/vision.png)

## Space

### Pitch control

The pitch control of each team, computed with databallpy. In areas without colour
neither team has an advantage.

```python
canvas.figure(scene, moment, [layers.get("pitch_control")]).save("pitch_control.png")
```

![Pitch control](gallery/pitch_control.png)

### Voronoi regions

The area closest to each player, computed with mplsoccer.

```python
canvas.figure(scene, moment, [layers.get("dominant_regions")]).save("dominant_regions.png")
```

![Voronoi regions](gallery/dominant_regions.png)

### Accessible space

The space that the team in possession can reach with a pass before the opponents, computed with
accessible-space.

```python
canvas.figure(scene, moment, [layers.get("accessible_space")]).save("accessible_space.png")
```

![Accessible space](gallery/accessible_space.png)

### Dangerous accessible space

The accessible space weighted by the probability of scoring from each location.

```python
layer = layers.get("accessible_space", dangerous=True)
canvas.figure(scene, moment, [layer]).save("dangerous_space.png")
```

![Dangerous accessible space](gallery/dangerous_space.png)

### Off-ball scoring opportunity (OBSO)

The probability of scoring with the next touch at each location (Spearman, 2018). It needs an xG
model, which can be your own. This example uses the one included in trackviz.

```python
from trackviz.annealing import package_xg

obso = layers.get("obso", xg=package_xg(), xg_name="trackviz's location xG")
canvas.figure(scene, moment, [obso]).save("obso.png")
```

![Off-ball scoring opportunity (OBSO)](gallery/obso.png)

## Pressing

### On-ball engagements

The defenders who engage the player on the ball, from SkillCorner's data. In this example the press
is the third of a chain of four, and the red line joins the points where each one started.

```python
canvas.figure(scene, 612, [layers.get("engagements")]).save("engagements.png")
```

![On-ball engagements](gallery/engagements.png)

### Pressing Intensity

The probability that each defender reaches each attacker within 1.5 seconds, computed with
unravelsports.

```python
layer = layers.get("pressing_intensity")
canvas.figure(scene, moment, [layer]).save("pressing_intensity.png")
```

![Pressing Intensity](gallery/pressing_intensity.png)

### Pressure and EPV

The pressure on the player on the ball, the number of passing options and the change in EPV of the
possession, from SkillCorner's data.

```python
canvas.figure(scene, moment, [layers.get("possession")]).save("possession.png")
```

![Pressure and EPV](gallery/possession.png)

### Arrival time pressure

The shortest time that an opponent needs to reach the player on the ball, shown on a timeline from
10 seconds before the frame to 5 seconds after it.

```python
canvas.figure(scene, moment, [layers.get("arrival_pressure")]).save("arrival_pressure.png")
```

![Arrival time pressure](gallery/arrival_pressure.png)

## Defending

### Offside positions

The offside line and the players in an offside position. When a pass is played, the line stays at
the position of the pass until the next touch. In this example there are three players in an offside
position when B. Vriends plays the ball.

```python
canvas.figure(scene, 48527, [layers.get("offside")], turf=True).save("offside.png")
```

![Offside positions](gallery/offside.png)

### Defensive block

The convex hull of the defending team, goalkeeper included, with its width and depth.

```python
canvas.figure(scene, moment, [layers.get("block")]).save("block.png")
```

![Defensive block](gallery/block.png)

### Last defensive line

The position of the last defender and the distance to the goal.

```python
canvas.figure(scene, moment, [layers.get("last_line")]).save("last_line.png")
```

![Last defensive line](gallery/last_line.png)

### Defensive lines

The defensive lines from SkillCorner's data. They are only available when the defence is organised.

```python
canvas.figure(scene, 790, [layers.get("defensive_lines")]).save("defensive_lines.png")
```

![Defensive lines](gallery/defensive_lines.png)

### Marking

The attacker marked by each defender, with a model based on Franks et al. (2015). The width of each
lane is the certainty of the model.

```python
canvas.figure(scene, moment, [layers.get("marking")]).save("marking.png")
```

![Marking](gallery/marking.png)

### Cover shadows

The accessible space that each defender takes away from the team in possession, computed with
accessible-space. Thicker rings are defenders that cover more dangerous space.

```python
canvas.figure(scene, moment, [layers.get("cover_shadow")]).save("cover_shadow.png")
```

![Cover shadows](gallery/cover_shadow.png)

## Movement and team shape

### Player movement

The movement of each player in the last three seconds and their velocity. The arrow ends where the
player would be after one second at the current velocity.

```python
canvas.figure(scene, moment, [layers.get("movement")]).save("movement.png")
```

![Player movement](gallery/movement.png)

### Off-ball runs

The off-ball runs from SkillCorner's data. The part of the run that has not happened yet and the
runs of the next five seconds are shown with lower opacity.

```python
canvas.figure(scene, 28168, [layers.get("runs")]).save("runs.png")
```

![Off-ball runs](gallery/runs.png)

### Formations

The formation of both teams and the role of each player of the team out of possession, computed with
the EFPI model from unravelsports over windows of five seconds.

```python
canvas.figure(scene, 790, [layers.get("formations")]).save("formations.png")
```

![Formations](gallery/formations.png)

### Phases of play

The phase of play of each team from SkillCorner's data. The grid shows the channels and thirds used
by SkillCorner.

```python
canvas.figure(scene, moment, [layers.get("phases")], grid=True).save("phases.png")
```

![Phases of play](gallery/phases.png)

## Event maps

The possession map shows one possession and the other maps show the events of a whole match, or of
the half, the phase or the frames selected with the argument `span`.

### Possession map

All the passes and carries of one possession, with the shirt number of each player. The example is
the possession before the goal.

```python
canvas.figure(scene, 21281, [layers.get("move_map")]).save("move_map.png")
```

![Possession map](gallery/move_map.png)

### Run map

The runs of one team. In this example only the runs behind the defence are included.

```python
layer = layers.get("run_map", team="home", subtypes=("behind",))
canvas.figure(scene, moment, [layer]).save("run_map.png")
```

![Run map](gallery/run_map.png)

### Line-breaking passes

The completed passes of both teams that broke a defensive line.

```python
canvas.figure(scene, moment, [layers.get("line_break_map")]).save("line_break_map.png")
```

![Line-breaking passes](gallery/line_break_map.png)

### Pressing map

The locations where one team pressed, shown as a density.

```python
canvas.figure(scene, moment, [layers.get("press_map", team="away")]).save("press_map.png")
```

![Pressing map](gallery/press_map.png)

### Zones of control

The team that started more than 55% of the possessions in each zone of the pitch.

```python
canvas.figure(scene, moment, [layers.get("zone_map")]).save("zone_map.png")
```

![Zones of control](gallery/zone_map.png)

## Options

The following examples show some of the options of `canvas.figure`.

### Custom colours

The colours used by the layers can be replaced with a theme. In this example the green, the red and
the blue are changed.

```python
club = Theme.preset("trackviz", "dark", safe="#00d18f", danger="#ff5a36", focus="#8f6bff")
canvas.figure(scene, moment, [layers.get("passing_options")], theme=club).save("club.png")
```

![Custom colours](gallery/club.png)

### Selected players and light theme

Layers can be drawn for one team or for a set of players.

```python
lolley = scene.match.roster.set_index("short_name")["player_id"]["J. Lolley"]
canvas.figure(scene, moment, [layers.get("movement")], who={int(lolley)},
              theme=Theme.preset("skillcorner", "light")).save("one_player.png")
```

![Selected players and light theme](gallery/one_player.png)

### Half pitch

The pitch can be cropped. Half pitches are drawn vertically, which is useful for set pieces.

```python
canvas.figure(scene, moment, [layers.get("pitch_control")], window="right",
              legend="side").save("half.png")
```

![Half pitch](gallery/half.png)

### Two layers

When several layers are combined, the first one is drawn with full colours and the others are faded.

```python
canvas.figure(scene, moment, [layers.get("passing_options"), layers.get("movement")]
              ).save("two_layers.png")
```

![Two layers](gallery/two_layers.png)

### Moving a player

Players can be moved to another position and the model is computed again. Moved players are drawn
with a dashed border and a dot shows the original position.

```python
from trackviz import whatif

vriends = scene.match.roster.set_index("short_name")["player_id"]["B. Vriends"]
moved = whatif.move(scene.at(moment), {int(vriends): (39.0, -10.0)})
canvas.figure(scene, moved, [layers.get("accessible_space", dangerous=True)]).save("moved.png")
```

![Moving a player](gallery/moved.png)

### Positional optimisation

The positions of the defending team that reduce the dangerous accessible space, with a maximum of
two metres in each direction. It uses the simulated annealing from databallpy.

```python
from trackviz import annealing

annealing.suggest(scene.at(moment), "danger").figure().save("suggestion.png")
```

![Positional optimisation](gallery/suggestion.png)
