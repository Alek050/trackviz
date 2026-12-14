# Preregistration: the clip built on the CPU against the GPU

Fixed before any window is built on the CPU. Its sha256 goes to the decision register.

**Question.** `docs/render3d.md` asks for one pipeline that gives the same bodies and the same
ball on a GPU or on a CPU. The fit runs 600 steps of Adam twice and the planting 400 more, in
float32, and two devices do not add in the same order. Built on the CPU, is the clip the one the
GPU builds?

**Predictions.** Jaime's and the agent's, one line each, in the decision register under brief 8,
written before this sheet.

**The window.** The clip, Klimala's goal in 1996435, tracking frames 28130 to 28206, 191 pose
frames and 22 players, on the code as it stands when the comparison is read.

**What is run.** `python docs/research/checks/render3d_devices.py build --device DEVICE OUT.npz`
builds the window as `build_data.py` builds it and keeps what is compared; `compare A.npz B.npz`
prints the measures below with PASS or FAIL. Three builds are compared with the GPU's, each with
the machine free and under a memory cap (`docs/to-do.md`, rule 79):

1. the CPU in the package's environment, `device="cpu"`, with the build of pymomentum that
   environment holds;
2. the CPU in an environment of its own with pymomentum's CPU build, which pins torch below 2.9
   where the package's environment holds 2.15, so it compares two versions of torch as well as
   two devices;
3. the GPU a second time, the control.

**What is compared.** For every player on every pose frame, the body as drawn, every vertex of
its mesh and of its boots after the fit, the stride of a body with no pose, the flight, the
planting and the rounding the page receives. And what is read off those bodies: each touch of
the ball (pose frame, player and kind), the ball as drawn, and Law 11's reading on every pose
frame (what sets the line, the line, and each attacker in an offside position).

**The tolerance and how it is read.** A body built on another device is the same body when the
device moves it less than the page's own rounding already does. The page draws MHR's pose
correctives on 64 components, within 1.60 mm of the exact ones at the 99th percentile and 14.8 mm
at most on the clip (`docs/research/state_of_the_art.md`, section 5, measured on 20 November). So
a build gives the GPU's bodies when all four hold:

- the distance between the two builds' vertices is 1.60 mm or less at the 99th percentile over
  every vertex of every body-frame, and 14.8 mm or less at most;
- every touch falls on the same pose frame, of the same player, with the same kind;
- the ball as drawn lies within 14.8 mm of the other build's on every pose frame;
- on every pose frame the line is set by the same thing and the same attackers are in an offside
  position, with the line within 14.8 mm.

The median distance, the body-frame and the vertex of the largest, the largest change of an
attacker's margin to the line and each build's time, memory and GPU memory are reported and
decide nothing.

**Controls.** The GPU built twice reads 0 on every measure, as two builds of one code give the
same `data.json` byte for byte. The CPU built twice in one environment is reported: if it does
not read 0, that difference is the floor a comparison across devices cannot go under, and the
tolerance is read against it.

**Before the whole build.** The CPU's time is projected from a fit of twenty steps on the clip's
bodies, and the whole build runs once that projection is written down.

**Stopping.** One build per device and environment and one comparison of each with the GPU's. A
fault found afterwards is written in a dated file beside this sheet before any rerun, and both
readings are given.

**Failure.** A measure over its tolerance, a touch that moves or an offside position that
changes, on build 1 or on build 2. It is reported as it comes, nothing is retouched to make it
pass, and how "the same bodies" is then worded is Jaime's decision. If MHR does not run on the
CPU at all the comparison is not read, and the lighter body drawn straight from the pose's
joints is Jaime's decision too.

**Confirmatory, and what it covers.** The tolerance comes from a measure taken before any CPU
build, so the comparison is confirmatory for the clip. One clip says nothing of a window whose
bodies the pose resolves worse.
