# Shift, stroke and detail checks

Use [signals.py](signals.py) on aligned data with NumPy. These measurements
do not generate images or determine whether an edit passes. Keep a separate
preservation check on protected content and inspect the full image.

## Compare a known horizontal shift

`phase_loss(reference, observed, dx=..., modes=...)` accepts matching
C × H × W feature arrays. Specify a rightward displacement in pixels for
each row or one for all rows. The reference spectrum gets a phase factor
exp(−2πik dx/W). The loss sums squared residuals over the retained modes
of an orthonormal Fourier transform and divides by C H W. Conjugate pairs
count twice. DC and the even-width Nyquist component each count once.
The second return value is the gradient with respect to the observation.

A full band and integer shifts reproduce periodic pixel MSE. Pass a mode
count from 1 through floor(W/2)+1, including DC. With fractional offsets
and even W, omit the self-conjugate Nyquist bin. Excluding modes hides
changes there. DC alone cannot detect a shift. Repeating structures can
match multiple offsets. A wrapped edge may give a false match on a crop.
For nonperiodic comparisons see [the operator guide](README.md).

## Check faded strokes on a white background

`stroke_alignment(reference, observed, region, target=..., block=..., floor=...)`
takes C × H × W intensities and H × W numeric weights, all in [0, 1].
It returns global weighted cosine similarity, observed-to-reference norm
ratio and mean block agreement, all on gaps from white. Both inputs need
some supported ink. On a block let A, B and C denote the weighted means
of squared reference gaps, squared observed gaps and paired products,
averaged over channels. With target ratio t and stabilizer f, agreement is

    (C + f) / sqrt((A + f/t) (B + f*t))

Use positive t and f. At proportional gaps with ratio t the score is one.
Choose f in squared intensity units. A large floor can hide weak strokes.
Blocks start at the top left, use a positive integer side length and
include clipped edges. Each block with ink on either side has equal weight.
A small isolated mark can therefore have a large influence. Changes in
background tone can mimic ink. Check legibility and contrast separately.

## Track fine detail across aligned observations

`curvature_spread(tone, support, axis=...)` returns the population standard
deviation of consecutive second differences and the number of triples.
Use a 2D intensity field and matching boolean mask. All three taps must be
inside the mask. Choose 1 for horizontal and 0 for vertical. Compare at
fixed resolution, exposure, registration and support, including a stable
control region. A single triple or constant second difference gives zero
spread. Noise, sharpening and motion can all increase it. The result alone
cannot identify a cause or measure fidelity.

```python
import numpy as np
from docs.library.operators.signals import curvature_spread, phase_loss, stroke_alignment

x = np.arange(15)[None, None, :]
a = np.ones((1, 4, 15)) - .8*(x == 7)
b = np.roll(a, 2, axis=-1)
loss, grad = phase_loss(a, b, dx=2, modes=8)
mask = np.ones(a.shape[1:])
scores = stroke_alignment(a, (1+a)/2, mask, target=.5, block=4, floor=.01)
spread, count = curvature_spread(a[0], mask > 0, axis=1)
assert loss < 1e-24 and grad.shape == a.shape
assert np.allclose(scores, (1, .5, 1)) and count == 52 and spread > 0
```

The Fourier and stroke checks adapt the objectives in PaintBench
`paint_0184` B001 and VeriEdit `ppt_0214` B002. The normalization,
region weighting and boundary rules above define the new interfaces.
The detail check generalizes a sequence diagnostic to masked triples.
[Offline tests](../../../tests/test_signals.py) cover numerical behavior
and failure cases. They give no estimate of model improvement.

