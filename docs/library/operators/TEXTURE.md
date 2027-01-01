# Keeping texture consistent across overlapping edits

When neighboring crops cover one painted surface, resizing the same texture separately to each crop puts the pattern in a different place. [texture.py](texture.py) samples each level in the coordinate system of the whole surface. Identical locations then receive identical texture values, regardless of the crop bounds or processing order.

The two NumPy functions adapt shared-field sampling and material-dependent wear from earlier street-scene development trials. Those trials used a common interpolated field for adjacent panels and separate scales for surface wear. This implementation accepts current-scene arrays, evaluates only the requested window and returns spatial strengths. It carries no historical fields, random seeds, model schedules or scores.

## Try two overlapping windows

Run from the repository root with NumPy. This synthetic example supplies the fields once. A stripe of protected cells crosses the overlap.

```python
import numpy as np
from docs.library.operators.texture import shared_texture, texture_weights

canvas = (48, 76)
rng = np.random.default_rng(8)
levels = [rng.normal(size=(4, 9)), rng.normal(size=(13, 17))]
eligible = np.ones(canvas)
eligible[:, 36:38] = 0

def weights(box):
    x0, y0, x1, y1 = box
    field = shared_texture(levels, [.7, .3], canvas, box)
    return texture_weights(field, eligible[y0:y1, x0:x1],
                           threshold=.2, slope=3., floor=.05)

left = weights((0, 0, 46, 48))
right = weights((30, 0, 76, 48))
assert np.array_equal(left[:, 30:], right[:, :16])
assert not right[:, 6:8].any()
```

## Calibrate on the current scene

* **Shared coordinates.** `canvas` is (height, width) in the feature grid. `box` is (left, top, right, bottom) with exclusive right and bottom edges. Translate crop coordinates to the same grid before calling. Keep the level arrays, gains and canvas fixed across all windows. A different local normalization can create seams even with identical samples.
* **Texture scales.** Each level is a finite 2-D scalar map. A small map gives broader variations at the same canvas size. Signed gains add or subtract levels without normalization. Sampling uses half-pixel centers, Keys cubic convolution with coefficient −0.75 and replicated borders. The interpolated field can overshoot the source range near sharp transitions, including near canvas edges.
* **Material protection.** `texture_weights` applies a sigmoid to the field relative to `threshold`. Positive `slope` controls steepness. The result ranges from `floor * eligibility` to `eligibility`. A zero eligibility always excludes the site. At the threshold, strength is halfway between these two bounds. Compute eligibility from the current scene and align it across windows. Exclude unrelated objects and details that should stay unchanged.
* **Application.** Assemble one strength map or normalize overlapping contributions before applying the edit. Applying the full correction twice in the overlap can create a visible band. These functions do not estimate depth, follow a moving surface, or guarantee agreement between independent model predictions.

## Verification

Run `python -m unittest discover -s tests -p test_texture.py -v`. The checks cover overlap, repeated borders, singleton dimensions, large canvases with small requests, material exclusions and invalid parameters. Compare global and windowed samples on a held-out surface before using the weights. Agreement tests the coordinate mapping. Evaluate the visual result and the cost of any subsequent edits separately.
