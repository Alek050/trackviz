---
hide:
  - navigation
  - toc
---

<div class="tv-hero" markdown>

<h1><img src="assets/trackviz-logo-horizontal-on-dark.svg" alt="trackviz"></h1>

Visualise football tracking models in 2D and 3D.
{ .tv-lead }

```bash
git clone https://github.com/jaime-oriol/trackviz && cd trackviz
pip install -e ".[models,kloppy]"
```

[Quick start](start.md){ .md-button .md-button--primary }
[Gallery](gallery.md){ .md-button }
[3D viewer](viewer.md){ .md-button }

</div>

trackviz is a Python package that draws the most used open-source tracking models, such as pitch
control or Pressing Intensity, and the values in SkillCorner's data, such as passing options, all
with the same style. The output can be a figure, a video or an interactive 3D page.

![Pitch control before the first goal of Sydney FC v Adelaide United](gallery/pitch_control.png){ .tv-shot }

## Contents

- [Quick start](start.md), how to install the package and draw the first figures.
- [Gallery](gallery.md), all the layers with the code to draw them.
- [3D viewer](viewer.md), an example that runs in the browser.
- [Adding your own model](your_model.md), a step by step guide.
- [Reference][trackviz.layers], the documentation of each module.

Developed by [Jaime Oriol](https://github.com/jaime-oriol) for the PySport x SkillCorner Analytics
Cup, with [SkillCorner's open data](https://github.com/SkillCorner/opendata). See the
[licence](licence.md).
