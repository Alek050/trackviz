# Deviation, 1 December 2026: how the device comparison was run

Written after the builds and their comparisons were read, so it changes none of them: it says
where the run parted from `render3d_devices.prereg.md`. A verifier in a clean context found each
of these against the sheet.

**Build 1 ran beside another job.** The sheet asks each build with the machine free. The first
CPU build in the package's environment ran while another session's browser was at work, and no
reading of the machine was kept before it. The bodies it gives do not depend on the load, so its
comparison with the GPU's is the one the sheet asks for; its time, the 4,096 s that
`render3d_devices.txt` prints for it, is no time of the build. The second CPU build, the
control, ran with the machine free, and its 747 s and 7.77 GiB are the CPU's.

**Build 2 was not made.** In an environment of its own, with torch 2.8.0 for the CPU and
pymomentum's CPU build 0.1.114.post0, `MHR.from_files` ends in a segmentation fault in
`Character.with_blend_shape` while mhr 1.0.1 loads MHR, with torch and mhr alone imported as
well. No clip was built there and no comparison read. The sheet foresees MHR not running on the
CPU at all, which is not the case: the package's own build of pymomentum fits on the processor.

**A comparison the sheet does not ask for was read.** The second CPU build was also set against
the GPU's, after its comparison with the first: 100.6 mm at the 99th percentile, 428.5 mm at
most and a median 3.10 mm, with 9 and 8 touches. It is exploratory and is not in
`render3d_devices.txt`, which holds the three the sheet names.

**The checks on a CPU build.** The sheet compares bodies, touches, the ball and Law 11's
reading. Whether a CPU build passes the lines of `check_realism.py` is another question, read
apart and after the comparisons, on a CPU build of its own (`docs/render3d.md`, "One pipeline,
two speeds").
