# PIECE image inspection helpers

A coding agent working on a precise image edit can measure where an object moved, look for changes in protected regions, then inspect a related experiment before modifying the next denoising program. These tools work locally without a GPU, network requests or model weights.

* [measure.py](measure.py) compares your own aligned images. It needs NumPy and Pillow.
* [displacement.py](displacement.py) checks signed motion errors and drift from corresponding points using the standard library.
* [regions.py](regions.py) measures the phase of repeated rows and excludes protected details from a contour with NumPy.
* [recolor.py](recolor.py) separates local color, tone and protected detail errors with NumPy.
* [landmarks.py](landmarks.py) checks individual points, eye contrast and fine detail inside protected regions. It also needs NumPy and Pillow.
* [lookup.py](lookup.py) searches [495 inspection sources](index.json) from three benchmarks with Python 3.10+ and the standard library. It can print a source file directly from [helpers.tar.xz](helpers.tar.xz) after checking both hashes.
* [SHA256SUMS](SHA256SUMS) covers the index, source archive, scripts and guide.

## Measure motion and preservation on your own image

Run from the repository root. The included PaintBench heart example uses the full 1280 × 960 canvas. Its requested movement is 15.23% of the 960-pixel content width.

```sh
python docs/library/helpers/measure.py docs/assets/heart-input.png docs/assets/heart-selected.png --color 255 255 0 --tolerance 35 --expected 146.208 0 --region 720 410 1041 591
```

The output is JSON. Here the horizontal shift is 145.999762 pixels, with a signed error of −0.208238 pixels. The selected yellow mask contains 14,660 pixels, compared with 14,729 in the source. A small centroid error can coexist with shape changes. The [frozen measurements](../../../analysis/geometry.csv) use unpadded coordinates, so both horizontal centroids differ by the same 160-pixel offset.

For a new case, use single-frame opaque images on the same grid. Apply orientation and align them first. Choose a distinctive target color and an editable rectangle enclosing the original and intended positions. Record the settings before comparing revisions.

| JSON field | Interpretation |
| --- | --- |
| `changed_grid` | Counts pixels where any channel changed by more than `--change` (default 5 on 8-bit RGB). Rows go top to bottom. Columns go left to right. `--grid` defaults to 4 cells on each axis. |
| `protected` | With `--region LEFT TOP RIGHT BOTTOM`, counts changes and reports mean absolute error in RGB levels across all pixels outside the editable rectangle. Right and bottom are exclusive. |
| `target` | With `--color R G B`, selects pixels **anywhere** within `--tolerance` per channel (default 30). The example's 35 gives R and G ≥ 220 and B ≤ 35. Multiple matching objects share one mask. |
| `target.shift_xy` | Edited centroid minus source centroid in pixel units. Right and down are positive. `--expected DX DY` also reports observed minus expected. An empty mask produces null displacement. |
| `target.*.edge_pixels` | Counts mask pixels with at least one non-mask four-connected neighbor. Pixels beyond the canvas count as background. This count alone cannot measure boundary alignment. |

These are revision diagnostics. Keep official benchmark metrics separate. Inspect the candidate visually when another object shares the target color, a shape is clipped or the background changes.

## Check a move with several landmarks

A single centroid can hide a missed part, and opposite errors can cancel in an average. [displacement.py](displacement.py) checks individual points and reports the largest moving error and the largest stationary drift separately. It needs only Python 3.10+.

Measure corresponding points on the original and the edit. Use the same canvas, origin and units for both. Positive x is rightward and positive y is downward. Keep a stationary reference near the object when possible. This synthetic example asks for an upward move of 2.5 pixels. The tip stays behind and the reference slips one pixel.

```json
{
  "before": {"cap": [2, 7], "tip": [5, 4], "pin": [1, 3]},
  "after": {"cap": [2, 4.5], "tip": [5, 4], "pin": [1, 4]},
  "requested": [0, -2.5],
  "stationary": ["pin"]
}
```

Save the measurements as `points.json` and run `python docs/library/helpers/displacement.py points.json` at the repository root. Each signed residual is `after - before - requested`. The tip has error `[0, 2.5]` and the pin has error `[0, 1]`. A stationary point always has an expected displacement of zero.

For independent motions, replace the vector with a map from every moving name to its requested vector. Omit the stationary names from this map. The `stationary` list is optional. The Python functions `displacement_errors` and `report` accept the same fields. The former returns signed error pairs, while the latter also gives Euclidean error lengths and the names sharing each nonzero maximum. A missing group has a null summary.

The caller supplies the correspondences. Check that the same detail is visible in both images before measuring it. Correct motion can coexist with a duplicate at the old location, a broken edge or changed texture. Inspect the vacated area, boundaries and protected regions separately.

## Inspect small details in a registered pair

Use this when a small reflection disappears even though the surrounding region has a low mean error. Choose landmarks on the source at its actual resolution. Both images must have the same size and orientation. For an intentional move, register corresponding locations first. Fixed coordinates cannot follow a moving object.

Save a JSON file like this synthetic example, replacing the size and coordinates with your measurements. Use any combination of the three groups. Coordinates are zero-based `[x, y]`. Boxes use `[left, top, right, bottom]` with exclusive right and bottom edges and at least three pixels on each side.

```json
{
  "size": [12, 8],
  "points": {"reflection": [9, 3]},
  "eyes": {"near": {
    "pupil": [4, 4], "glint": [4, 3], "sclera": [1, 4],
    "iris": [[3, 4], [5, 4]]
  }},
  "protected": {"trim": [7, 1, 12, 7]}
}
```

From the repository root, run `python docs/library/helpers/landmarks.py source.png edited.png checks.json`. The command writes a JSON report to standard output and leaves the images untouched.

* Compare RGB and luma at each point. Luma uses 0.299 R + 0.587 G + 0.114 B on 8-bit channels. The two eye gaps subtract pupil luma from glint luma and median iris luma respectively. Sample visible iris pixels clear of highlights.
* In each box, read mean absolute RGB error alongside the largest channel change. The first maximum in row order is given in full-image coordinates. Its location is null for unchanged boxes.
* Compare the edited and source luma Laplacians on the box interior. The amplitude ratio divides their Euclidean norms. Signed alignment is their cosine. A polarity flip can retain the same amplitude while reversing alignment. A zero denominator produces null. A one-pixel registration error can also lower alignment.

These checks help locate details to inspect at full resolution. They do not assign a pass, determine edit quality or change benchmark scores.

## Check a repeated background and limit a local edit

[regions.py](regions.py) returns coordinates and boolean masks for an existing image grid. It needs NumPy. Both functions work on measurements you provide and leave the images alone.

### Follow a row across a gap

On a visible part of a shelf, measure the vertical position of a reference edge and the distance to the next edge. Fit a separate baseline and pitch for each continuous surface. A post, corner or change in perspective can split a surface even if it looks like one long row.

```python
import numpy as np
from docs.library.helpers.regions import reflected_rows

y, x = np.ogrid[:height, :width]
baseline = intercept + slope * x
row, phase, column = reflected_rows(
    x, y, baseline, pitch, offset, left, width=right - left, drift=drift
)
edge_band = np.abs(phase) <= tolerance
```

The grid, baseline and positive pitch must broadcast together. Supply the other arguments as scalars in pixels. Row zero starts at `baseline - offset`. The row number is the floor of `(y - baseline + offset) / pitch`, so rows above it can be negative. Phase is the signed vertical distance to the numbered edge. In exact arithmetic it ranges from `-offset` inclusive to `pitch - offset` exclusive. Use a tolerance for floating-point boundary checks.

The reference column shifts by `row * drift` and reflects at both ends of the closed interval from `left` to `right`. Choose a visible reference interval with positive width. Fractional columns are valid. Use the phase to compare measured edge positions on either side of a gap. Inspect the actual contrast and continuity too. A folded coordinate alone cannot establish that the texture matches.

### Protect an overlapping foreground detail

```python
from docs.library.helpers.recolor import ellipse
from docs.library.helpers.regions import cutout_support

radius_squared = ellipse(x, y, cx, cy, rx, ry, slope)
support = cutout_support(foreground, radius_squared, protected)
```

Use two boolean masks and a finite nonnegative field on the same two-dimensional grid. A pixel is included only if it belongs to the foreground, its squared radius is strictly below one and it is outside the protected mask. Other contours can use the same convention. An empty result is valid. Check the selected area before using it in a loss. Even zero overlap does not guarantee preservation after decoding. Compare protected details in the output separately.

## Diagnose local recoloring

[recolor.py](recolor.py) takes NumPy arrays and returns error maps. It is useful when a color change also washes out the pupil or shifts a reflection. It does not edit the image. For the same output, compare the color target, the original tone and each protected feature independently.

From the repository root, supply aligned RGB arrays with shape `(height, width, 3)` on the same numerical scale. Use boolean masks on that grid. Measure the center, radii, slope, visible area and protected details on the current image.

```python
import numpy as np
from docs.library.helpers.recolor import ellipse, guard_weights, iris_terms

y, x = np.ogrid[:source.shape[0], :source.shape[1]]
iris = (ellipse(x, y, cx, cy, rx, ry, slope) < 1) & visible
editable = iris & ~(pupil | glint)
terms = iris_terms(source, edited, iris, pupil, glint, target_rg, target_rb)
weights = guard_weights(eye_region, pupil, glint, region_gain, pupil_gain, glint_gain)
print("Color error", terms["hue"][editable].mean())
print("Tone error", terms["tone"][editable].mean())
protected = ~editable
if protected.any():
    loss = terms["outside"] + terms["pupil"] + terms["glint"]
    print("Weighted preservation error", np.average(loss[protected], weights=weights[protected]))
```

* **Geometry.** `ellipse` returns a squared radius. Positive slope moves the center line down as x increases. This is a shear. A strict cutoff below one excludes the boundary. Clip the result to the visible iris to avoid supervising eyelids.
* **Color and tone.** Supply desired R−G and R−B differences as scalars or full grids. The hue term sums their squared errors. Its units are squared channel differences. The tone term squares the luma change with weights 0.299, 0.587, 0.114. To test preservation, derive the gaps from the source in floating point before subtraction.
* **Protection.** Glint and pupil masks must be disjoint. Both take priority over the iris. The three preservation maps report mean squared channel change per pixel. Each map is zero off its support. Report each small detail separately as well as any weighted average. Gains add to a base weight of one.
* **Limits.** Use fixed registration or align the corresponding locations first. A moving glint can look like a color error. Squared errors scale with the square of the channel range. Compare like scales and inspect the edit visually.

For related historical approaches, compare the soft region functions in C³-Edit c3_0089 B001 and c3_0094 B008 with the fixed RGB target in PaintBench paint_0426 B001. The helper is a separate measurement tool. Archive entries do not establish an improvement in model quality.

## Find the code behind a check

```sh
python docs/library/helpers/lookup.py heart shift --json
python docs/library/helpers/lookup.py 图表 保留 --limit 3
python docs/library/helpers/lookup.py --show PaintBench-Full/paint_0046/inspect_case.py
```

Use space-separated terms. All terms must match. The finder checks the path, top-level function names, topic labels and source form. Use `--limit 0 --json` to return all matching records. Examples include `components`, `orientation`, `radial`, `edges`, `histogram`, `scanlines`, `grid`, `palette`, `crop` and `preservation`. Topic labels come from code patterns and may need confirmation by reading the source.

| Editing problem | Source path for `--show` | What to reuse |
| --- | --- | --- |
| Move an object and preserve its surroundings | `PaintBench-Full/paint_0046/inspect_case.py` | Palette assignments, centroid change, overlap at the old position and a grid outside the swept region |
| Count separate shapes | `PaintBench-Pilot/paint_0004/inspect_case.py` | Four-connected components and area in content coordinates |
| Measure a ring | `PaintBench-Full/paint_0128/radial.py` | Annular color statistics and radial sampling around a chosen center |
| Recolor a chart while keeping margins clear | `VeriEdit-Full/chart_0003/inspect_chart.py` | Source ink colors, tick windows and stray pixels near the border |
| Check label spacing and line widths | `VeriEdit-Full/chart_0054/measure.py` | Group neighboring occupied columns and measure occupied spans |
| Compare small scene details on different grids | `C3-Edit-Full/c3_0044/inspect_case.py` | Map a crop to a second image and inspect both at a common scale |

## Coverage and reuse

The archive contains 495 files across 367 distinct case names. The sources span PaintBench (248), VeriEdit-Bench (214) and C³-Edit (33), including pilot or earlier runs where available. A case can have several checks. The same case name can appear in more than one run. These counts describe source files and do not count benchmark scores, successful edits or distinct algorithms.

`index.json` records the archive digest and a `records` array. Each record contains `path`, `collection`, `case`, `topics`, `functions`, `sha256` and `form`. The path uniquely identifies the file inside the archive.

* `script` (172 files) retains the original computational statements with normalized formatting. These scripts can expect experiment-specific input trees and verification records.
* `excerpt` (323 files) retains inspection code after removing local bookkeeping, writes, machine bindings or supporting infrastructure. Excerpts may contain unresolved identifiers. Supply your own inputs and extract the measurement you need.

Use `--show` to **read** the historical sources. It does not extract or execute them. Adapt the relevant calculation to your region, palette and resolution, then validate it on a known pair. Do not run an archive member as an unattended job. No source images, case receipts, private run logs, evaluator answers or model weights are bundled here. See the [MIT license for original project code](../../../LICENSE).
