# Aligning local detail and matching surface appearance

[appearance.py](appearance.py) contains three NumPy operators for C × H × W feature arrays. Use paired features from the same scene and representation. All spatial masks have shape H × W. The inputs stay unchanged.

| Symptom | Operator | Source |
|---|---|---|
| A small mark has drifted a few cells · 局部细节错位 | `align_detail` | [Concert AF101, local matching](../../../inference/scenes/concert/AF101/program.py#L159-L182) |
| Similar materials have different feature statistics · 材质匹配 | `match_material` | [Studio AG104, activation moments](../../../inference/scenes/studio/AG104/program.py#L149-L175) |
| An object looks detached from a supporting surface · 接触区域色调 | `contact_tone` | [Concert AF101, floor and proximity](../../../inference/scenes/concert/AF101/program.py#L194-L212) |

## Small alignment example

Run from the repository root with NumPy. This example introduces a known one-cell shift. It measures alignment in the interior and checks the locked border separately.

```python
import numpy as np
from docs.library.operators.appearance import align_detail

ref = np.random.default_rng(7).normal(size=(4, 20, 24))
estimate = np.zeros_like(ref)
estimate[:, :, 1:] = ref[:, :, :-1]
region = np.zeros(ref.shape[1:], dtype=bool)
region[1:-1, 1:-1] = True
out, peak = align_detail(ref, estimate, region, search=2,
                         sharpness=20., penalty=.2, floor=1e-6)
area = np.s_[:, 5:-5, 5:-5]
assert np.linalg.norm((out-ref)[area]) < np.linalg.norm((estimate-ref)[area])
assert np.array_equal(out[:, ~region], estimate[:, ~region])
```

## How to use the operators

**Local detail.** Set `search` to the maximum expected offset per axis in cells. The operator subtracts a local 7 × 7 mean, compares channel directions, and averages valid cosine similarities within 3 × 3 neighborhoods. A softmax over candidate shifts combines samples from the estimate. Larger `sharpness` favors the best match. Positive `penalty` discourages long moves by squared distance. The search cost grows with the number of offsets. Start with a small cropped feature grid.

Zero region weights exclude both input and output cells. Positive weights scale the output adjustment. Cells with no valid match above the feature norm floor keep their input and return a peak weight of zero. The peak measures how concentrated the mixture is. A single candidate can have weight one even when it is wrong. Repeated patterns, gaps and intended changes of shape require independent inspection. Use this only where correspondence is expected.

**Material statistics.** Call `match_material(features, donor, receiver, strength=..., mean_gain=..., spread_bounds=..., floor=...)`. Supply disjoint regions for the reference material and the area to change. Use weights in [0, 1]. The function moves channel means toward the donor and rescales deviations with a bounded ratio of standard deviations. Set `spread_bounds` to positive lower and upper limits bracketing one. The positive floor stabilizes low-variance channels. Both gains lie in [0, 1].

The returned features preserve each original vector norm. This limits changes in magnitude, so the final means and spreads may differ from those of the donor. Vectors below the norm floor or near cancellation are left unchanged. Check angular differences and compare the protected material separately. Avoid transferring between unrelated objects solely because their colors match.

**Contact tone.** Call `contact_tone(reference, estimate, surface, receiver, offset=(dx, dy), radius=..., floor=..., contrast=..., strength=...)`. It returns an additive feature correction and a proximity gate. Supply a boolean sample of a representative surface, excluding the object. The receiver weights restrict where correction is allowed. They do not exclude nearby features from the neighborhood statistics.

The reference patch establishes a median feature vector and a median squared distance. The positive floor has squared feature units. The dimensionless contrast threshold separates likely surface cells from nearby dissimilar features. Positive integer offsets shift the influence right and down. Use a nonnegative box radius. The correction follows the difference between the two surface medians, scaled by the gate and a strength in [0, 1]. Patterned floors and unrelated edges can trigger the same response. This is a tone cue with no depth or physical shadow model.

## Scope

The standalone versions use bounded sampling, explicit masks and configurable thresholds. They omit scene-specific regions, model hooks and schedules. Run `python -m unittest discover -s tests -p test_appearance.py -v` with NumPy installed. Synthetic shifts and numerical invariants test behavior independently of model quality.
