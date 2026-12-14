# Licence

MIT License

Copyright (c) 2026 Jaime Oriol

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
associated documentation files (the "Software"), to deal in the Software without restriction,
including without limitation the rights to use, copy, modify, merge, publish, distribute,
sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial
portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT
NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES
OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

The licence above does not cover the trackviz logo ("The logo", below).

---

## Third-party notices

### `src/trackviz/vision.py`

The field-of-view and occlusion models are ported from the reference implementation of:

> Joris Bekkers, *Wide Open Gazes: Quantifying Visual Exploratory Behavior in Soccer with Pose
> Enhanced Positional Data*, MIT Sloan Sports Analytics Conference 2026.
> Code: https://github.com/USSoccerFederation/ssac26_visual_exploratory_behavior

That work is distributed under the BSD 3-Clause Licence and is redistributed here under its terms:

```
BSD 3-Clause License

Copyright (c) 2025 UnravelSports

Redistribution and use in source and binary forms, with or without modification, are permitted
provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this list of conditions
   and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions
   and the following disclaimer in the documentation and/or other materials provided with the
   distribution.

3. Neither the name of the copyright holder nor the names of its contributors may be used to endorse
   or promote products derived from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR
IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND
FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR
CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER
IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF
THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

This project includes code and contributions from:
    - Joris Bekkers (UnravelSports)
```

The port works in per-match centred metres, follows the reference code rather than the paper for
the angular speed coefficient, turns the occluder's torso as the paper describes rather than as the
reference code does, and keeps torso sizes in metres at any grid resolution. Those changes are
documented in the module.

Two checks reach the same reference and redistribute none of it:
`docs/research/checks/readme_figures.py` fetches the reference at commit 9c4b37c into a cache
outside the repository and runs its `plot.py` unchanged to draw the README's first figure, and
`docs/research/checks/vision_reference_torso.py` imports its `src/vision.py` from a clone it is
given.

### `src/trackviz/fonts/`

Chakra Petch (Copyright 2018 The Chakra Petch Project Authors, google/fonts at a4c8c2a) and Inter
(Copyright 2016 The Inter Project Authors, release 4.1) ship as font files under the SIL Open Font
License 1.1, whose full text travels beside them (`OFL-ChakraPetch.txt`, `OFL-Inter.txt`). The
fonts are unmodified and are not sold on their own.

### `src/trackviz/style.py`

The `skillcorner` preset takes its colours from the brand palette published in skillcornerviz
1.2.2 (`skillcornerviz/utils/skillcorner_colors.py`, MIT, Copyright SkillCorner). SkillCorner's
display face, Shentox (emtype), is commercial and is neither shipped nor fetched: the preset uses
it only where it is already installed.

### `src/trackviz/viewer/page.html`

The 3D page loads three.js 0.186.1 and its addons from cdn.jsdelivr.net when it opens, under the
MIT licence (Copyright © 2010-2026 three.js authors), and Chakra Petch and Inter from Google Fonts;
neither is redistributed in the page. Its film grain hashes each pixel with Wellons's lowbias32,
from hash-prospector (https://github.com/skeeto/hash-prospector), released into the public domain
under the Unlicense.

### The logo

The trackviz logo, its mark and its wordmark, in `docs/brand/` and in the two horizontal logos the
package draws on its figures (`src/trackviz/brand/`), is the project's mark and is not licensed
under the MIT licence above. The wordmark's K, c and I are traced from SkillCorner's wordmark.

### `docs/research/checks/`

These scripts check the package against other work and are not part of it.

- `accessible_space_passes.py` ports accessible-space's `check_synthetic_pass` (accessible-space
  2.1.1, MIT, Copyright (c) 2024 Jonas Bischofberger) and compares the port with the original pair
  by pair (`--pin`); the port is under the same MIT terms as above, with that copyright notice.
- `obso_reference.py` runs against a clone of LaurieOnTracking at commit 7ed3ff8 (MIT, Copyright
  (c) 2021 Friends-of-Tracking-Data-FoTD) and the unpacked wheel of openstarlab-spaceeval 0.0.10,
  MIT by the licence file in that wheel (Copyright (c) 2021 Friends-of-Tracking-Data-FoTD, 2022
  Masakiyo Teranishi and Keisuke Fujii, 2025 Titouan Jeannot, Keisuke Fujii and OpenSTARLab), where
  its PyPI metadata names Apache 2.0. Neither is redistributed.
- `tabpfn_xg.py` downloads the weights of TabPFN v2 (Prior-Labs/TabPFN-v2-clf on Hugging Face)
  through tabpfn 9.2.0 (Apache-2.0, Copyright (c) 2026 Prior Labs GmbH). The weights are under the
  Prior Labs License v1.1, Apache 2.0 with an added attribution, and are not redistributed; a
  figure drawn with them says "Built with PriorLabs-TabPFN", as that licence asks of anything made
  available with them.
- `smoothing.py` calls pynumdiff (MIT) and OneEuroFilter (BSD-3-Clause, Copyright 2023 Inria),
  `floodlight_arrival.py` calls floodlight (MIT), and `vision_figure2.py` reads the paper's PDF
  (arXiv:2602.18519v1) through PyMuPDF (GNU AGPL 3.0 or Artifex's commercial licence); each is
  installed apart, and none is redistributed.
- `own_model.py` sets its figure beside a photo of the slide it rebuilds, Performance Insights 26's
  "Why the counter-press failed", which is not in the repository; without it the comparison is
  left out.

### `docs/prototypes/words/`

`words.py`, a demo outside the package, writes and reads back its paragraphs through the Claude
Code CLI (`claude -p`), © Anthropic PBC, all rights reserved, its use subject to Anthropic's legal
agreements; it is installed apart, and nothing of it is redistributed.

### Data

SkillCorner open data (https://github.com/SkillCorner/opendata) and its body pose
(https://huggingface.co/datasets/SkillCorner/opendata-bodypose), both MIT, Copyright (c) 2020
SkillCorner. No data is redistributed in this repository. The documentation site's 3D page, built
apart (`docs/site/build.py`), carries 48 seconds of one match, its tracking, its events and bodies
fitted to its pose, with that licence beside it (`docs/site/pages/licence.md`).

### Dependencies

Each under its own licence. The core uses numpy, pandas, pyarrow, scipy, joblib, matplotlib,
mplsoccer and cmcrameri, whose Scientific colour maps 8.0 are Fabio Crameri's (MIT), and imports
Pillow (MIT-CMU) and cycler (BSD-3), which matplotlib brings; the `dev` extra adds pytest,
pytest-xdist and ruff (MIT), colour-science (BSD-3) as the reference the style tests check against,
and playwright (Apache-2.0), whose Chromium the 3D page's checks drive; the `docs` extra builds the
documentation site with Zensical (MIT) and mkdocstrings-python (ISC); the optional extras add
databallpy and accessible-space (both MIT), unravelsports (MPL-2.0, called as a library, its source
never copied into this project's files) with polars (MIT), which `trackviz.formations` imports,
kloppy (BSD-3), and MHR, the Momentum Human Rig by Meta (Apache-2.0, its code and its assets; the
assets are fetched from MHR's v1.0.1 release at first use and are not redistributed here; a page
the 3D viewer writes carries the body made from them, so one that is published goes with MHR's
licence, as the documentation site's does), with
pymomentum and trimesh (MIT) and roma (BSD-3), which bring torch. A test and a check read fonts
through fontTools (MIT), which matplotlib brings, and `rebuild.py` reads the free memory through
psutil (BSD-3) where it is installed.

## Prior work

trackviz was built for the PySport x SkillCorner Analytics Cup, edition 2, whose rules allow prior
work that is licensed and declared. What it takes from earlier work, the author's own included:

| piece | origin | how it enters |
|---|---|---|
| the vision model | Bekkers, *Wide Open Gazes* (BSD-3-Clause) | ported with attribution (`src/trackviz/vision.py`, above), its departures declared in the module |
| orientation from joints | the author's AWS project | the method, applied to the open data's 29 named joints |
| kinematics | the author's xTR (`s02_tracking.py`) | ported |
| the visual kit | the author's Opta Forum 2026 work, AWS project and xTR (`s15_viz.py`) | the conventions consolidated, every component written again |
| moving players and recomputing what they change | xTR (`s14`), the Opta Forum 2026 work, Stein et al. 2019, and Amar Shah's annealing in databallpy (MIT) | the concept, declared |
| off-ball runs and passing decisions | the author's Opta Forum 2026 work | the concept, declared; no component reused |
| set pieces | the author's Hudl project | the concept, declared; no component reused |
