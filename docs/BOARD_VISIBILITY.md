# Board visibility

A homography maps points on the ice. The puck can sit beside the boards, where the dasher or the camera angle hides it. `hockey_research/rink_visibility.py` asks a different question from calibration: given the camera pose, is the puck on a clear line of sight?

Rink geometry used here, in feet, origin at centre ice:

- Ice: 200 × 85, corner radius 28.
- Dasher: 3.5 ft high. Kick plate: 1 inch.
- Glass: 5 ft above the dasher on the sides, 8 ft on the ends.
- Glass is transparent. A ray that meets glass continues to the ice or the dasher behind it.

Visibility of a point:

- `VISIBLE`: the camera-to-point segment does not meet a board face.
- `PARTIALLY_OCCLUDED`: the puck disk is cut by a board silhouette.
- `FULLY_OCCLUDED`: the puck centre is behind a board face.
- `UNKNOWN`: camera pose is not recoverable.

A recovered pose is not a full 3-D calibration. Zhang recovery from the ice homography assumes square pixels, principal point at the image centre, and zero skew. When PTZ bundle adjustment solved the shot, that pose is used instead. A pose that cannot reproject the ice is left unknown.

## Puck states

`hockey_research/puck_board.py` keeps direct detections marked observed. Board occlusion is called only when the puck is fully hidden. A visible gap at the far boards stays `TEMPORARILY_UNLOCALIZABLE`.

Other states: `PARTIALLY_OCCLUDED`, `OCCLUDED_NEAR_BOARD`, `OCCLUDED_FAR_BOARD`, `REACQUIRED`.

While the puck is unobserved in a board shadow, the tracker keeps motion hypotheses: coast, board rebound, or stop near a skater. Uncertainty grows with the gap. Hypothesis coordinates are not written back as observations. Completed events ignore those predicted frames and record whether the puck was seen.

Dasher pixels are not mapped through the ice homography.

## Calibration record

Each processed frame in `meta.json` `calib_frames` stores:

- calibration method
- residual
- confidence
- pose source and camera centre when a pose exists
- camera motion since the previous calibrated frame
- whether the frame is a shot cut

Confidence is higher for `ba_ptz` than for other methods, and it falls as residual grows. These numbers describe the fit. They are not a measured rink-coordinate error against surveyed landmarks.

## Benchmark

```bash
python3 hockey_research/bench_board_visibility.py /path/to/cache --out /tmp/board_bench.json
```

On a real cache the script reports observed-sample localization proxies, reacquisition delay, calibration residual and motion, dasher-pixel detections, and hypothesis frames. It does not score visibility-class accuracy unless a label file is supplied. No such label file is in the repo yet.

Unit tests for the geometry and the board state live in `tests/test_rink_visibility.py` and `tests/test_puck_board.py`. Those tests check the rules. They are not a measurement of broadcast accuracy.
