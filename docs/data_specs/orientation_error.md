# Orientation error: measured against estimated

Written by `orientation_error.py`; do not edit by hand. Both matches with body pose, on
the pose frames that land exactly on a tracking frame. The estimate is the direction of
travel from `trackviz.kinematics`; the measurement is the unsmoothed pose.

Angles in degrees, unsigned, wrapped to [0, 180]. A random guess on a circle has a
median error of 90 degrees, which is the bar any estimate has to clear.

## Match 1925299

304,998 player-frames with both a measured pose and a velocity.

| jump | n | median | p25 | p75 | p90 | within 30 | within 45 | worse than 90 |
|---|---|---|---|---|---|---|---|---|
| velocity -> shoulders | 304,998 | **22.3** | 9.8 | 53.4 | 125.5 | 60.0% | 71.2% | 15.6% |
| shoulders -> head | 304,998 | **17.0** | 8.0 | 28.5 | 38.8 | 77.7% | 95.3% | 0.3% |
| **velocity -> head** | 304,998 | **40.6** | 18.8 | 74.5 | 129.0 | 38.6% | 54.3% | 19.1% |

Shoulder span measured by the pose on 1,540,715 player-frames: median 0.370 m, p5 0.339 m, p95 0.403 m.

### By speed

| speed (m/s) | n | velocity -> shoulders | shoulders -> head | velocity -> head |
|---|---|---|---|---|
| <0.5 | 22,247 | 81.3 | 12.0 | **84.4** |
| 0.5-1.5 | 93,458 | 30.7 | 15.8 | **49.2** |
| 1.5-3 | 106,946 | 20.4 | 17.5 | **38.4** |
| 3-5 | 68,744 | 16.3 | 19.3 | **31.6** |
| 5-7 | 12,738 | 14.1 | 20.4 | **29.7** |
| >7 | 865 | 11.6 | 17.9 | **23.2** |

## Match 1996435

313,024 player-frames with both a measured pose and a velocity.

| jump | n | median | p25 | p75 | p90 | within 30 | within 45 | worse than 90 |
|---|---|---|---|---|---|---|---|---|
| velocity -> shoulders | 313,024 | **21.4** | 9.4 | 50.5 | 119.4 | 61.5% | 72.5% | 14.6% |
| shoulders -> head | 313,024 | **17.5** | 8.3 | 29.1 | 39.3 | 76.6% | 95.2% | 0.2% |
| **velocity -> head** | 313,024 | **40.3** | 18.9 | 72.5 | 124.5 | 38.5% | 54.8% | 18.0% |

Shoulder span measured by the pose on 1,571,830 player-frames: median 0.367 m, p5 0.340 m, p95 0.396 m.

### By speed

| speed (m/s) | n | velocity -> shoulders | shoulders -> head | velocity -> head |
|---|---|---|---|---|
| <0.5 | 24,017 | 81.9 | 13.4 | **85.8** |
| 0.5-1.5 | 90,672 | 29.1 | 15.8 | **48.1** |
| 1.5-3 | 106,796 | 19.8 | 17.9 | **38.5** |
| 3-5 | 72,615 | 15.8 | 19.9 | **32.2** |
| 5-7 | 16,804 | 13.6 | 21.5 | **30.7** |
| >7 | 2,120 | 12.2 | 21.6 | **30.1** |

