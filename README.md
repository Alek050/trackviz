<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/brand/trackviz-logo-horizontal-on-dark-flush.png">
    <img alt="trackviz" src="docs/brand/trackviz-logo-horizontal-on-light-flush.png" height="72">
  </picture>
</h1>

<a href="LICENSE.md"><img alt="Licence MIT" src="https://img.shields.io/badge/licence-MIT-22E067"></a>
<img alt="Python 3.12" src="https://img.shields.io/badge/python-3.12-3480FC">
<a href="https://github.com/SkillCorner/opendata"><img alt="Data SkillCorner Open Data" src="https://img.shields.io/badge/data-SkillCorner_Open_Data-121212"></a>

Visualise football tracking models in 2D and 3D.

[Documentation](https://jaime-oriol.github.io/trackviz/) ·
[Video](https://youtu.be/qwbXQpElFFw)

trackviz is a Python package that draws the most used open-source tracking models, such as pitch
control or Pressing Intensity, and the values in SkillCorner's data, such as passing options, all
with the same style. The output can be a figure, a video or an interactive 3D page.

## Why trackviz

Many tracking models are open source, but they often reach the coach as the default plot of the
library that computes them. These plots can be hard to read for someone who did not build the model,
and a model that a coach cannot read is not going to be used. The visualisation also tends to be the
last step of a project, with little time left for it. trackviz provides a standard figure for each
model in a few lines of code.

The figure below shows what J. Lolley (Sydney FC) can see as the ball reaches him before the second
goal against Adelaide United, according to the model by Joris Bekkers. The plot at the top comes
from the model's reference code and the one at the bottom from trackviz.

![Field of view drawn with the reference code of the model and with trackviz](docs/figures/vision-before-after.png)

## Features

- Figures at slide size, mp4 videos and a 3D page, all drawn from the same layers.
- Colours, fonts, logo and layout can be changed with keywords or with a theme file.
- Layers can be drawn for both teams, one team or selected players.
- Players can be moved to another position, and most models that use positions are computed again.
- Tracking data from any provider supported by [kloppy](https://kloppy.pysport.org) can be used for
  the models that only need positions. This has only been tested with SkillCorner's data, as the
  Analytics Cup does not allow other data.
- New models can be added from a separate package.

All figures follow the same design rules, based on research on how people read charts
(Heer and Bostock, 2010), Datawrapper's guides and the WCAG contrast guidelines. Each figure has a
descriptive title, a legend and a caption with the source of the model. Green is used for space that
a team can reach, red for danger and blue for passing options, the offside line and the field of
view.

Estimated values are drawn with dashed lines. In the next figure, the head direction of P. Kikianis
is measured with the body pose data. There is no body pose for P. Klimala at that moment, so his is
estimated from his run.

![Field of view of a player with measured head direction and of another with estimated head direction](docs/figures/vision-measured-estimated.png)

## Installation

trackviz requires Python 3.12. Saving videos also requires ffmpeg.

```bash
git clone https://github.com/jaime-oriol/trackviz && cd trackviz
python -m venv .venv && source .venv/bin/activate
pip install -e ".[models,kloppy]"
```

The examples use [SkillCorner's open data](https://github.com/SkillCorner/opendata) (20 matches of
the A-League 2024/25), which is stored with [Git LFS](https://git-lfs.com). The commands below
download one match. Remove `--include` to download all of them.

```bash
git lfs install
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/SkillCorner/opendata ../opendata
git -C ../opendata checkout 4340d27
git -C ../opendata lfs pull --include "data/matches/1996435/*"
export TRACKVIZ_DATA=$PWD/../opendata/data
```

## Quick start

```python
from trackviz import layers
from trackviz.scene import Scene
from trackviz.viz import Theme, canvas

# load a match
scene = Scene.load(1996435)

# draw pitch control at a frame
canvas.figure(scene, 21272, [layers.get("pitch_control")]).save("pitch_control.png")

# draw the movement of the home team with a light theme
canvas.figure(scene, 21272, [layers.get("movement")], who="home",
              theme=Theme.preset("skillcorner", "light")).save("movement.png")
```

From the command line, you can list all the layers with their source, licence and tests, or save a
video.

```bash
python -m trackviz.layers
python -m trackviz.viz.video passage 1996435 21220 21281 passing_options movement --out goal.mp4
```

## Models

- Pitch control and positional optimisation (databallpy)
- Pressing Intensity and formations (unravelsports)
- Accessible space, dangerous accessible space and cover shadows (accessible-space)
- Voronoi regions and team shape (mplsoccer)
- Field of view (ported from Bekkers' code), off-ball scoring opportunity (Spearman) and marking
  (Franks et al.), implemented in trackviz
- xThreat, xPass, EPV, pressure, off-ball runs and pressing chains (SkillCorner)

## 3D viewer

The two matches with body pose data can also be viewed in 3D in the browser, with the same models on
the pitch. The viewer includes several cameras, the point of view of each player, a 2D board and
lists of the events. Players can be dragged to another position, which updates the offside line, the
Voronoi regions and the field of view.

The viewer and the two figures above need the body pose data (1.3 GB).

```bash
git -C ../opendata lfs pull --include "data/matches/1925299/*"
for match in 1925299 1996435; do
  curl -L --create-dirs -o ../opendata/data/bodypose/raw/$match.jsonl.zip \
    https://huggingface.co/datasets/SkillCorner/opendata-bodypose/resolve/main/raw/$match.jsonl.zip
done
pip install -e ".[avatars]"
python docs/research/checks/readme_figures.py --out docs/figures
python -m trackviz.viewer 1996435 21250 21290 --out goal.html
```

The viewer can be built without a GPU, but it takes longer.

## Adding your own model

Models can be added from a separate package, without changing the code of trackviz. The
[guide](docs/your_model.md) explains the steps with an example.

## Limitations and future work

- In the 3D viewer, only the offside line, the Voronoi regions and the field of view are updated
  when a player is moved. The other models are only recomputed in Python for now.
- Text descriptions of the figures are not part of the package yet. There is a
  [demo](docs/prototypes/words/model_card.md) for pitch control.
- The figures have not been tested with coaches.

## Licence and acknowledgements

trackviz is released under the MIT licence. It builds on earlier projects by the author, which are
declared in [LICENSE.md](LICENSE.md) with the libraries used and their licences. The structure of
the code is described in [architecture.md](docs/architecture.md). The data is provided by
SkillCorner.

Developed by [Jaime Oriol](https://github.com/jaime-oriol) for the PySport x SkillCorner Analytics
Cup (Analyst Track).
