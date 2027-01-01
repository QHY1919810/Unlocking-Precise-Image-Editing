# Viewpoint changes and detail protection

[flight.py](flight.py) provides six NumPy operators adapted from three PIECE development cases. Use these as building blocks when the frame should remain still, scenery should move behind it, or a change of light should preserve a thin edge. All geometry, feature maps and masks come from the current task.

| Problem | Function | Original program and relevant lines |
|---|---|---|
| A road and a façade move at different rates · 舱外分层运动 | `flyover_grid` | [helicopter AN182, 115–137](../../../inference/scenes/helicopter/AN182/program.py#L115-L137) |
| The horizon should roll and pitch inside a fixed frame · 舱内视角变化 | `cockpit_grid` | [cockpit AM103, 102–130](../../../inference/scenes/cockpit/AM103/program.py#L102-L130) |
| Fixed bars are duplicated in the moving view · 前景遮挡 | `sample_visible` | [AM103 window and wiper handling](../../../inference/scenes/cockpit/AM103/program.py#L102-L130) and [AN182 foreground protection](../../../inference/scenes/helicopter/AN182/program.py#L137-L173) |
| A coarse feature map loses fine structure · 同景跨尺度拟合 | `lift_features` | [AN182 patch fit and lift](../../../inference/scenes/helicopter/AN182/program.py#L174-L205) |
| Thin edges shift after a round trip between scales · 掩膜约束下的残差反投影 | `refine_lift` | [AN182 road](../../../inference/scenes/helicopter/AN182/program.py#L318-L359) and [display](../../../inference/scenes/helicopter/AN182/program.py#L425-L466) |
| Thin markings drift as illumination changes · 重打光保细线 | `detail_correction` | [hangar AK101 local energy](../../../inference/scenes/hangar/AK101/program.py#L146-L159) and [correction](../../../inference/scenes/hangar/AK101/program.py#L256-L260) |

## Try an inverse map

Run this example from the repository root. It uses an artificial two-channel field.

```python
import numpy as np
from docs.library.operators.flight import cockpit_grid, sample_visible

h, w = 24, 40
y, x = np.indices((h, w))
features = np.stack([np.sin(x / 3), np.cos(y / 2)])
frame = (y >= 19) | (x == 16)
xy, front = cockpit_grid((h, w), ((w-1)/2, (h-1)/2), 32, roll=8, pitch=3)
moved, supported = sample_visible(features, xy, fixed=frame, occluded=frame, front=front)
np.testing.assert_array_equal(moved[:, frame], features[:, frame])
unseen = ~supported & ~frame
print("Unobserved moving sites", unseen.sum())
```

Feature arrays use `(channels, height, width)`. The coordinate at `xy[y, x]` is the source location to sample for destination `(x, y)`. Use pixel centers from zero through width or height minus one. Positive y points down. Convert calibration and masks to the feature grid before calling these functions. Preserve the aspect ratio or calibrate the axes separately. The NumPy reference works in float64 and does not retain gradients.

### Choose the camera model

* **Rotation about the optical center.** Supply a principal point, focal length in grid units and angles in degrees. `cockpit_grid` rotates the sampling ray clockwise for positive roll, then applies pitch. Apparent image motion is the inverse. Pass its front-facing mask to the sampler. The view assumes square pixels, a pinhole camera and no camera translation.
* **Forward motion down a corridor.** `flyover_grid` returns a sampling grid and an inverse-depth proxy. Set the projected corridor axis and roll center with `center`. The vertical distance below the horizon approximates ground depth in inverse-depth units. Horizontal distance from the axis times `wall_slope` estimates the side walls, capped by `wall_cap`. The stronger term fades to ground only between two ordered row limits in `transition`. A radial factor of `1 / (1 + travel * depth)` gives the inverse displacement. The sign convention for roll matches the rotation operator. Check the horizon and the transition on both sides. This approximation cannot recover arbitrary scene depth.
* **Visibility.** `fixed` marks destination coordinates that must remain unchanged. `occluded` marks unavailable source samples. The masks may differ. The sampler discards hidden neighbors before normalizing the remaining bilinear weights. This generalization replaces the original case-specific strip interpolation. Unsupported sites retain their input values and have false support. Inspect the returned mask before using those values. Newly revealed content requires a separate decision.

### Fit two scales within one scene

Given aligned maps of size `C × H × W` and `C × 2H × 2W`, call `lift_features(coarse, fine, query, ridge)`. It fits an affine map from each replicated-border 3 × 3 neighborhood to a 2 × 2 block. The regularizer multiplies the mean diagonal of the centered input Gram matrix. Use a positive value and a nonconstant reference. The temporary solve has dimension `9 * C`. For large maps, budget memory for the patch matrix before calling. The query can differ in spatial size, but must share the representation and channels. Compute a fresh fit for each scene.

Hold out a spatial region with a gap between fit and evaluation patches. Compare error there to a simple nearest-neighbor lift. Verify the output block order and inspect small structures. An improved fit on the training patches alone cannot establish transfer.

### Refine coarse features against a fine target

Use `refine_lift` when a known fine target has lost a line or other structure after conversion to a coarse map. Fit on aligned features from the same scene. The target must have the same channels as the starting map, with twice or four times its width and height. A fourfold projection uses the same fitted map twice. Verify that it predicts both scales adequately.

```python
import numpy as np
from docs.library.operators.flight import lift_features, refine_lift

rng = np.random.default_rng(8)
coarse = rng.normal(size=(1, 10, 12))
fine = coarse.repeat(2, axis=1).repeat(2, axis=2)
start = np.zeros((1, 5, 7))
region = np.zeros(start.shape[1:])
region[1:-1, 1:-1] = 1
target = lift_features(coarse, fine, start + region, ridge=0.02)
result, (before, after) = refine_lift(
    coarse, fine, start, target, region,
    ridge=0.02, damping=0.5, iterations=6, limit=0.3,
)
assert after < before
assert np.array_equal(result[:, region == 0], start[:, region == 0])
```

Let `F` denote the fitted affine projection, `x` the starting map, and `M` the spatial weights in [0, 1]. Conjugate gradients approximately minimize
`||F(x + M d) - target||² + damping * ||d||²` over corrections `d`.
The transpose folds replicated border contributions back onto their original cells. The historical program discarded outer padding terms away from its area of interest. This adaptation also scales the entire correction down if its largest absolute component exceeds `limit`. It returns the original values if the total squared target error fails to decrease. The reported error pair excludes damping. Inspect local errors separately.

**Protection scope.** A zero weight freezes the coarse cell. Its projected fine block can still change through neighboring 3 × 3 patches. For strict fine protection, map protected fine cells to their parent blocks, expand by one coarse cell in every direction, and repeat for each level before zeroing those region weights. Check the projected result. The target must be meaningful everywhere because the fit measures error across the entire output. A lower reconstruction error offers no guarantee of visual improvement.

The solve uses one forward projection and transpose to initialize, at most one pair per iteration and one final projection. Each level materializes patch matrices. Start with small maps and few channels. The synthetic example checks consistency only.

### Preserve detail while changing light

`detail_correction(reference, estimate, region, radius=..., floor=..., gain_bounds=..., limit=...)` returns an additive feature residual. The reference and estimate must already be aligned. Use a numeric region in [0, 1]. A box mean with truncated borders separates local detail. The estimated-to-reference RMS ratio scales the reference detail before subtracting the current detail. Supply a positive variance floor, gain bounds bracketing one and a positive absolute correction limit. An additive brightness offset alone should produce zero correction. A large mask can restore unwanted texture, so exclude areas whose geometry, content or material should change.

## Validation scope

The tests cover coordinate signs, pitch, the transition between depth models, foreground leakage, invalid projections, held-out patch prediction and detail clipping. Run `python -m unittest discover -s tests -p test_flight.py -v` with NumPy installed. No benchmark replay or model is required. These are extracted numerical operators. The original programs also have scene-specific inputs, schedules and additional controllers. Their scores and computational budgets do not transfer to this module.

