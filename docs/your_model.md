# Adding your own model

This guide explains how to draw your own model with trackviz. The model is written in a separate
package, so the code of trackviz does not change.

As an example, we build a layer called "Who is free", which shows the distance from each player of
the team in possession to the nearest opponent. The figure below shows the pass before J. Lolley's
goal for Sydney FC against Adelaide United. P. Klimala has the ball with an opponent 1.9 m away, and
the nearest opponent to Lolley, who receives the pass and scores, is 7.1 m away.

![Distance from each player of the team in possession to the nearest opponent](figures/who-is-free.png)

Before starting, install trackviz and set `TRACKVIZ_DATA` as described in the
[README](../README.md).

## 1. Choose the output type

A layer is a class that receives a frame and returns one of six output types. The output type
determines how the model is drawn in the figure, the video and the 3D viewer.

| Output | Use it for | How it is drawn |
|---|---|---|
| `PerPlayer` | a value for each player | a ring around each player, and a table next to the pitch |
| `PerPair` | a value for each pair of players | a lane between the two players |
| `Surface` | a value for each point of the pitch | a heatmap |
| `PerFrame` | a value for each frame | a line on a timeline below the pitch |
| `Paths` | trajectories | trails |
| `Marks` | points, lines, arrows or polygons | the shapes themselves |

In our example there is one distance for each player, so we use `PerPlayer`. A layer can also return
several outputs. See `tests/plugins/xregain` for an example.

## 2. Create the package

```bash
mkdir who-is-free && cd who-is-free
```

The package has two files. `pyproject.toml` registers the layer with the `trackviz.layers` entry
point.

```toml title="pyproject.toml"
[project]
name = "who-is-free"
version = "0.1.0"
dependencies = ["trackviz"]

[project.entry-points."trackviz.layers"]
who_is_free = "who_is_free:WhoIsFree"

[build-system]
requires = ["setuptools>=77"]
build-backend = "setuptools.build_meta"

[tool.setuptools]
py-modules = ["who_is_free"]
```

`who_is_free.py` contains the layer.

```python title="who_is_free.py"
"""Who is free: how far each player of the team on the ball is from the nearest opponent."""
import pandas as pd
from scipy.spatial.distance import cdist

from trackviz.layers import Layer, PerPlayer


class WhoIsFree(Layer):
    name = "who_is_free"
    citation = "SkillCorner's separation, distance to the closest opponent (specification, p. 64)"
    licence = "MIT"
    verdict = "IMPLEMENT"
    provenance = "derived"
    recomputes = True
    pinned_by = ("test_who_is_free.py::test_it_agrees_with_the_provider",)

    def title(self, ctx):
        return "Who is free" if self.team(ctx) else "The ball is out of play"

    def credit(self):
        return "Distance to the nearest opponent, by who-is-free"

    def team(self, ctx):
        on_the_ball = ctx.scene.in_possession(int(ctx.frame["frame_id"]))
        return {i: side for side, i in ctx.match.team_ids.items()}.get(on_the_ball)

    def compute(self, ctx):
        players, roster, team = ctx.players, ctx.match.roster, self.team(ctx)
        keepers = roster.loc[roster["position"] == "GK", "player_id"]
        ours = players[(players["team"] == team) & ~players["player_id"].isin(keepers)]
        theirs = players[players["team"] != team]
        # `initial` lets a frame with nobody tracked on it through, as no one to draw
        metres = cdist(ours[["x", "y"]], theirs[["x", "y"]]).min(axis=1, initial=float("inf"))
        metres = pd.Series(metres, index=ours["player_id"])
        return PerPlayer(values=metres, vmax=10, style="space", heading="Nearest opponent",
                         key={"3 m": 3, "6 m": 6, "10 m or more": 10},
                         cells=metres.to_frame("Metres"), table={"Metres": ".1f"})
```

The distance is computed with `cdist`. The goalkeeper is not included. The rest of the code
describes the layer:

- `title` is the title of the figure. It should describe what is shown, without the name of the
  method. Here it also tells the reader when the ball is out of play.
- `credit` is the caption of the figure, with the source of the model.
- `style` sets the colour. Each style belongs to one of four groups, which are green (space that a
  team can reach), red (danger), blue (passing options, the offside line and the field of view) and
  black or white (neutral). The list is in `trackviz.style.MEANINGS`. `"space"` is green.
- `vmax` is the value at which the ring has its maximum width, in this case 10 m. If it is not set,
  the maximum of each frame is used and the rings of two frames cannot be compared.
- `key` sets the values shown in the legend and `table` the columns of the table.
- `provenance` says how the value is obtained. Layers marked as `"estimated"` are drawn with dashed
  lines.
- `recomputes` says if the layer can be computed again when a player is moved. If it is `False`, the
  layer is not drawn on those frames.
- `citation`, `licence` and `verdict` describe the source of the model, and `pinned_by` the test
  that checks it.

## 3. Draw the figure

Install the package and check that trackviz finds the layer.

```bash
pip install -e .
python -m trackviz.layers
```

Then draw it at the frame of the pass.

```python title="draw.py"
from trackviz import layers
from trackviz.scene import Scene
from trackviz.viz import canvas

scene = Scene.load(1996435)
canvas.figure(scene, 21272, [layers.get("who_is_free")]).save("who_is_free.png")
```

```bash
python draw.py
```

## 4. Check other themes and a video

It is a good idea to check the layer on the light theme, on the turf, with a moved player and in a
video, since a problem may only be visible in one of them. In this example B. Vriends is moved next
to Lolley.

```python title="looks.py"
from trackviz import layers, whatif
from trackviz.scene import Scene
from trackviz.viz import Theme, canvas

scene, layer = Scene.load(1996435), layers.get("who_is_free")
canvas.figure(scene, 21272, [layer], theme=Theme.preset("trackviz", "light")).save("light.png")
canvas.figure(scene, 21272, [layer], turf=True).save("turf.png")

ids = scene.match.roster.set_index("short_name")["player_id"]
moved = whatif.move(scene.at(21272), {ids["B. Vriends"]: (39.3, -9.5)})
canvas.figure(scene, moved, [layer]).save("moved.png")
```

```bash
python looks.py
python -m trackviz.viz.video passage 1996435 21220 21281 who_is_free --out who_is_free.mp4
```

Saving the video requires ffmpeg. The layer is also available in the 3D viewer.

## 5. Test the model

The values should be compared with a known source, such as the results of the paper or the reference
code. SkillCorner's data includes this distance at the start of each possession
(`separation_start`), so we compare both for the outfield players of the team in possession.

```python title="test_who_is_free.py"
from trackviz import layers
from trackviz.scene import Scene


def test_it_agrees_with_the_provider():
    """Within half a metre of SkillCorner's separation in 95% of the possessions compared."""
    scene, layer = Scene.load(1996435), layers.get("who_is_free")
    gaps = []
    for e in scene.events[scene.events["event_type"] == "player_possession"].itertuples():
        (out,) = layers.run(layer, scene.at(e.frame_start))
        if e.player_id in out.values.index:
            gaps.append(abs(out.values[e.player_id] - e.separation_start))
    assert len(gaps) > 500 and sum(gap <= 0.5 for gap in gaps) >= 0.95 * len(gaps)
```

```bash
pip install pytest
python -m pytest test_who_is_free.py
```

## Checklist

- The title describes what the figure shows and the caption names the model.
- All the elements on the pitch are in the legend.
- Estimated values are marked as estimated.
- The layer has been checked on the dark theme, the light theme, the turf and a video.
- There is a test that compares the values with an external source.

For more details, see [architecture.md](architecture.md) for the design of the package and
[layers.md](layers.md) for the list of layers.