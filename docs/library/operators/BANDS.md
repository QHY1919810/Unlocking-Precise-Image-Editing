# Local contrast within a material

Use [bands.py](bands.py) on feature maps from the current scene. Both functions return additive corrections. Start with a small multiplier and inspect the target and its surroundings separately. Choose one correction for the observed failure.

| Observation | Function | Evidence to check first |
| --- | --- | --- |
| One patch looks smoother than comparable patches | `peer_contrast` | The patches have similar scale, texture and focus. The weak patch still has useful detail. |
| Small strokes drift under a lighting change | `stroke_correction` | Reference strokes belong at exactly the same locations in the estimate. |

Pass finite real arrays in channels × height × width order. Use numeric region weights in [0, 1] on the same spatial grid. Zero weights exclude samples from local means and block output there. Set `radius` in cells, `floor` in squared feature units and `limit` in feature units. Trim negligible weights. Each positive cell needs a mean weight of at least 1e-10 in its clipped square window.

## Try both on a small feature grid

```python
import numpy as np
from docs.library.operators.bands import peer_contrast, stroke_correction

y, x = np.indices((9, 21))
reference = ((x+y) % 2).astype(float)[None]
region = ((x >= 7) & (x < 14)).astype(float)
peers = np.stack([x < 7, x >= 14]).astype(float)
estimate = np.where(region > 0, .4*reference + .3, reference)
options = dict(radius=1, floor=.001, limit=.1)
delta, boost = peer_contrast(estimate, region, peers, max_boost=.5, **options)
strokes = stroke_correction(reference, estimate, region, gain_bounds=(.9, 1.1), **options)
assert 0 < boost <= .5
for update in (delta, strokes):
    assert update.any() and (abs(update) <= .1*region).all()
```

## How to judge an update

**Peer comparison.** Subtract each patch's own weighted box mean. Average squared residuals across channels and positions with that patch's weights. Each nonempty peer casts one equal vote for the target power. Divide this target by the weak patch's power plus the floor, take the square root, subtract one and clamp to [0, max_boost]. The second return value reports this fractional boost before clipping. Only the weak patch's own residual is amplified. Compare the RMS gap to the peers before and after. A flat patch has nothing to amplify. A noisy patch can get noisier even if the gap closes.

**Aligned strokes.** Within the region, normalize reference detail by the ratio of local estimate RMS to reference RMS. Both powers include the floor. Bound the gain, subtract the current detail and remove the local mean of that error before clipping. This extra pass reduces broad drift. Clipping and soft coverage can leave a nonzero mean. Check stroke position and local exposure separately. A displaced guide can create a second edge.

Compared with [detail_correction](flight.py), the stroke operator excludes other materials from every local statistic and filters the residual again. A box can still bridge disconnected parts inside the same mask. Split those parts if they require different treatment. Process each peer independently of the target. The peer computation takes one additional box pass per peer.

## Provenance and limits

The peer rule adapts [chess AL103](../../../inference/scenes/chess/AL103/program.py#L468-L476). The stroke rule adapts [Kowloon AIN102](../../../inference/scenes/kowloon/AIN102/program.py#L404-L413). Both come from the scenes collection. The general versions use normalized support, explicit component limits and caller-selected scales. The peer rule also masks the initial smoothing. The stroke rule removes the full local error mean. Original schedules and scene geometry stay with the historical programs.

[Offline tests](../../../tests/test_bands.py) cover the arithmetic, boundaries, protected cells, mistaken alignment and noise amplification. These checks establish feature behavior only. Model quality needs an independent image review.

