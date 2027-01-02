# Shared research for PIECE

Use a symptom to find a check before spending a generation. Each
[card](entries.json) links a failure mode to a callable, its limits,
an example and offline tests. The [lookup](lookup.py) reads only this
index. It uses the Python standard library and runs no candidate code.

## Before generation

From the repository root, list the cards or narrow the search.

```sh
python docs/library/research/lookup.py
python docs/library/research/lookup.py texture drift --json
python docs/library/research/lookup.py --id prefix
```

All terms must occur in the ID, problem, trigger, keywords or callable
names. Matching ignores case. An empty JSON list means no matching card.
Try fewer terms or consult the [source library](../README.md).

| Symptom | Open a runnable example | Check before accepting |
| --- | --- | --- |
| Ghost outline | [reveal_plane](../operators/REVEAL.md) | Hold out known material and inspect the old edge |
| Texture drift | [point_contrast and frequency_moments](../operators/PATTERNS.md) | Compare locations and phase |
| Failed local reuse | [local_window and checked_refresh](../operators/NEIGHBORHOODS.md) | Require finite support and a full fallback |
| Drift after rollback | [refresh_mask and terminal_prediction](../operators/TEMPORAL.md) | Verify the parent and inspect static detail |
| Extra contact arc | [cap_sections and edge_offsets](../operators/CAPS.md) | Count misses and inspect competing edges |
| Faded marking | [ink_projection](../operators/PATTERNS.md) | Check weak contrast and protected strokes |
| Flat reflection | [side_prior and band_stats](../operators/STRIPS.md) | Check detail inside the band and both sides |
| Hand occlusion | [contact_masks](../operators/TRACKING.md) | Separate blocked sites from off-frame motion |
| Stale optimizer state | [seed_moments](../operators/TRACKING.md) | Check trust and direction before reuse |
| Broken perspective lines | [steer_features](../operators/TRACKING.md) | Check the slope and protected crossings |
| Repeated edge enhancement | [drift_trust and shared_detail](../operators/GUIDANCE.md) | Inspect the component shared by two cues |
| Lost mirrored emblem | [quad_grid](../operators/REGISTRATION.md) | Check orientation and native stroke spacing |
| Ambiguous cavity | [edge_offsets](../operators/CAPS.md) | Separate near and far evidence from interior highlights |
| Color flash | [channel_deficit_loss](../operators/HIGHLIGHTS.md) | Exclude genuine tinted reflections and compare adjacent frames |
| Dimmed glint | [highlight_target](../operators/HIGHLIGHTS.md) | Protect highlights and check channel ratios |
| Costly retry | [local_window](../operators/NEIGHBORHOODS.md) | Include calibration and discarded crops in the work total |
| Missed grid blocks | [packed_counts](../operators/PROBES.md) | Check overlapping masks and straddling changes |
| Biased boundary measurements | [boundary_rows](../operators/PROBES.md) | Verify local row mapping and the paired payload |
| A letter closes up | [separation_loss](../operators/SEPARATION.md) | Inspect the gap, the whole string and nearby marks |
| Two probes sample different positions | [compare_rows](../operators/ROWCHECK.md) | Verify context and report missing positions separately |

Read the trigger and limits before selecting a method. Define the intended
change, the protected content, one expected failure and the fallback.
Calibrate measurements on the current input. For example, a recovered
dot count can hide lost correspondence. Align the grids first, count
coincident peaks on common support and inspect the surrounding lines.
Run the relevant test file, for example
`python -m unittest discover -s tests -p test_patterns.py` with NumPy
installed. Keep source, weights and initial noise fixed across revisions.

## After review

Keep a local record for each attempt, including rejections.

1. Record the card ID, code revision, actual call or reason for skipping,
   source identity and applicable protocol. A search hit alone only records discovery.
2. Compare the intended edit and protected regions separately. Record the
   measurement definition, denominator, missing support, visible failures,
   fallback use and cost including retries. Record the review decision.
3. Compare with earlier observations by problem, method and code revision.
   Amend the existing boundary when it explains the failure. Keep untested
   explanations in separate local notes as hypotheses.
4. Before sharing a new method, check an independent input, a protected
   region and a failure case. Publish only the general rule, reviewed code
   references and reproducible checks. Keep private examples, parameters,
   identifiers, traces and outputs out of the public index.

All current cards have `scope` set to `offline`. Their evidence describes
numerical behavior and, where available, observations from earlier trials.
A historical acceptance applies only to that attempt. Claims about model
quality or speed require separate matched measurements. Search excludes
unreviewed hypotheses.
