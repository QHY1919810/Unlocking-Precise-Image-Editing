# Directional spill and material highlights

[illumination.py](illumination.py) provides three NumPy functions for changing light near a window or bringing out existing bright details. They operate on features from the current scene. Use them from a checkout with NumPy installed. No trained parameters or trial data are required.

| Editing question | Function | Source in the development archive |
|---|---|---|
| Which side of a window frame faces a projected light? 窗框受光 | `aperture_spill` | [Cockpit AM103, projected light and pane probes](../../../inference/scenes/cockpit/AM103/program.py#L218-L236) |
| Which feature direction separates two patches? 明暗或材质方向 | `reference_direction` | [AM103, lighting reference](../../../inference/scenes/cockpit/AM103/program.py#L214-L217), [tone directions](../../../inference/scenes/cockpit/AM103/program.py#L237-L250), [hangar AK101, two material references](../../../inference/scenes/hangar/AK101/program.py#L295-L302) |
| Which small details already stand out along that direction? 定向高光 | `highlight_residual` | [AK101, positive horizontal and local contrast](../../../inference/scenes/hangar/AK101/program.py#L298-L308) |

## Try a synthetic window

The example uses three abstract feature channels. Light falls on a narrow frame to the left of an opening. The upper edge stays protected. The last two calls measure the direction of the lit patch and extract bright ridges along it.

```python
import numpy as np
from docs.library.operators.illumination import (
    aperture_spill, highlight_residual, reference_direction,
)

y, x = np.indices((9, 15))
opening = (x >= 7) & (x < 12) & (y >= 2) & (y <= 6)
frame = (x >= 4) & (x < 7) & (y >= 2) & (y <= 6)
spill = aperture_spill(opening, frame, (14, 4), [1, 2, 3], [3, 2, 1])
assert spill[4, 6] > spill[4, 4] > 0
assert not spill[~frame].any()

features = np.array([1., .5, .1])[:, None, None] * spill
axis = reference_direction(features, frame & (x == 6), frame & (x == 4),
                           min_norm=.01)
detail = highlight_residual(features, axis, frame, radii=(0, 2), limit=.2)
assert detail[:, 4, 6].any()
assert not detail[:, ~frame].any()
```

## Applying the cues

**Spill.** Supply aligned opening and receiving surface weights in [0, 1]. The light is a projected (x, y) point in the same grid, possibly outside the frame. Each cell samples the opening toward the light at positive grid distances. Bilinear interpolation allows fractional offsets. The output is the weighted mean multiplied by the receiver and by one minus the opening. Invalid taps contribute zero, including taps beyond the light. The weights must be nonnegative with positive sum.

This two-dimensional estimate can reach through an intervening object. Define the receiver conservatively and exclude foreground objects. Set the receiving mask to zero for protected surfaces. Check a reversed light and an empty opening. The original experiment also used a distance envelope, a broad ambient term and a scene-specific projection. Those remain separate decisions.

**Direction.** Use aligned C × H × W features and H × W reference masks. Choose two patches of similar material under different light, or different materials under similar light. The unit vector points from the negative mean to the positive mean. Optionally pass `exclude` to remove one nuisance direction, such as approximately neutral brightness. Choose `min_norm` above the noise level of the reference difference. Weak contrast or empty support raises an error. Remove padding before estimating patch statistics. Confirm the direction on separate patches. Normalization discards magnitude, so choose an independent gain before applying any change.

**Highlights.** The function projects features onto a unit vector, subtracts the local mean, and retains only positive differences up to `limit`. Each difference is multiplied by its region weight and mapped back along the vector. Use (vertical, horizontal) radii. A horizontal neighborhood emphasizes vertical ridges. A square neighborhood responds in both dimensions. Windows shrink at image borders. The mask protects the output only. Adjacent features outside the mask still affect the local mean. Inspect the sign, silhouette and thin lettering before adding the residual. A reversed vector can emphasize dark markings.

## Checks and limitations

Run `python -m unittest discover -s tests -p test_illumination.py -v` with NumPy. Tests cover fractional probes, missing samples, a reversed light, nuisance removal, clipped windows, protection and invalid inputs. A directional cue can also respond to a painted stripe. These checks establish numerical behavior only. No denoising schedule, model benefit or benchmark score is implied.
