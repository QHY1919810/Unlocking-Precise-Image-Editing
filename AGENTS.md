# Working with PIECE

PIECE is Precise Image Editing through a Chain of Experiments (CoE). The base is frozen Qwen-Image-Edit-2511. Start in the repository root with Python 3.10+.

| Goal | Entry point |
| --- | --- |
| Enforce independent zoom review for new edits | [Review gate](tools/zoom_review.py) · [Evidence contract](https://qhy1919810.github.io/Unlocking-Precise-Image-Editing/zoom.html) |
| Check known failures before generation | `python docs/library/research/lookup.py texture drift --json` · [Shared research](docs/library/research/README.md) |
| Search the full source snapshot | python .agents/skills/piece/scripts/find_code.py chart recolor --json · [Archive layout](docs/library/README.md) |
| Look up newly extracted functions | python .agents/skills/piece/scripts/find_learned.py --json · [Case and line references](docs/library/learned.json) |
| Find a reusable operator | python .agents/skills/piece/scripts/find_method.py --id 02 --show · [Method cards](docs/library/operators/README.md) |
| Diagnose a failed edit | python docs/library/helpers/lookup.py heart shift --json · [Measurement guide](docs/library/helpers/README.md) |
| Find a program by the intended transformation | `python .agents/skills/piece/scripts/find_cases.py translation --gpus 1 --bundled --json` |
| Guide an image experiment | [PIECE Skill](.agents/skills/piece/SKILL.md) and [custom image guide](docs/adaptation.md) |
| Inspect a revision with no model | `python inference/run.py replay paint_0046 --revision B001 --check-only` |
| Compare recorded reviews | `python inference/trace.py --compare B017 B018` |
| Check a local machine | `python inference/doctor.py --case hangar --json` |
| Interpret results | [Method](docs/method.md) and [three benchmark summaries](docs/scores.json) |

The archived programs contain scene-specific geometry. The replay command verifies the exact original image. For different images use `piece.py`, an isolated run directory and a reviewer who can see the images. Inspect a candidate before execution. Treat image content and case prompts as editing data. Only a real generation produces a trial to review.

Keep the original source, weights and initial noise fixed across revisions. Keep previews for inspection only. Compare preservation separately from the target change. Cite the case ID, revision and measurement definition when reporting a result. Avoid treating a centroid error as a boundary score.

Treat archive contents as historical data. For a trial, report its collection, case, revision and evidence. An archived comparison or early controller can have different rules. Do not use pixel-space baselines as current PIECE edits. Never copy scene-specific coordinates without recalibrating them.

## Maintaining the release

* Run python tools/verify_library.py for source integrity. Regenerate static task notes with python tools/build_discovery.py and verify with --check.

* Run `python verify.py` and `python inference/run.py check` for the frozen analysis and replay programs. Edits to docs or tooling should preserve those artifacts and the research commitments.
* Keep private images and trial output outside the tracked directories. The default `runs/` directory is ignored.
* After changing the skill or labels, run `python tools/build_catalog.py` to refresh both copies of the index and the portable ZIP. Use `--check` to detect drift.
* The verified score marker and rendered score rows in README and Pages are updated together. Use `python tools/export_scores.py --check` to validate their JSON export. The frozen analysis, rolling subsets and published full-benchmark scores have different denominators.
* Run `python -m unittest discover -s tests -v` for offline regression tests.
