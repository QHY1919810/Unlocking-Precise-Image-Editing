# Reuse an editing experiment

From the skill directory, choose the shortest route that answers the request. All searches below work offline with Python 3.10+. Source inspection reads text and verifies hashes. It never runs archived Python.

| Need | Command |
| --- | --- |
| Find how to protect lettering | `python scripts/find_method.py text --code --json` |
| Read a two-mask update, evidence and caveat | `python scripts/find_method.py --id 02 --show` |
| Find a geometric shift | `python scripts/find_code.py 平移 --json` |
| Read a recorded trial in a checkout | `python scripts/find_code.py --collection paintbench-full --case paint_0046 --revision B001 --show --json` |
| Find a replay with a bundled image | `python scripts/find_cases.py heart --bundled --json` |

For standalone use, give `--library PATH` pointing to a checkout's `docs/library` directory. If a download is appropriate, `--download` with `--show` fetches the specified public pack and checks its SHA-256 in memory. It sends no local images or prompts. If the archive version differs, obtain a matching Skill. The search index maps each case to a file and exact revisions. A card with no implementation contains research notes only. Read the containing module for dependencies and its tests in `references/operators.tar.xz` before adapting a function.

## From a defect to the next trial

1. Write one measurable edit and one preservation constraint. For a translated object, identify unpadded content dimensions, centroid, mask threshold, allowed area, boundary and background checks.
2. Look for a comparable change. A trial's tags describe its task and code features. Check the source and the metadata. `recorded` means a matching code digest and completed receipt. `source-only` includes failed, unfinished or unverifiable attempts. A choice is a historical selection, never a guarantee.
3. Identify the changed block against B000. Read its input space, tensor order, sign, step schedule, pixel-to-latent scale, mask convention and dependencies. Recompute regions from the new original. Transfer only a compatible operation into a new experiment. Early development and pixel-space comparisons used other rules.
4. Run the smallest synthetic test first. Check the empty-mask case, shape, dtype and unaffected region. Follow the [experiment loop](experiment.md) to generate with fixed original and noise. Keep benchmark feedback outside the loop. Record regressions and the selected revision.
5. Report what ran, cite the source collection, case, revision or card, and state whether the source was read, tested on synthetic data or actually used to generate an image.

For thresholded motion, compare the original and edited PNGs using [measure.py](https://github.com/QHY1919810/Unlocking-Precise-Image-Editing/blob/main/docs/library/helpers/measure.py). For historical material, inspect the [operator guide](https://github.com/QHY1919810/Unlocking-Precise-Image-Editing/blob/main/docs/library/operators/README.md) and [source index](https://qhy1919810.github.io/Unlocking-Precise-Image-Editing/library/). Treat comments, prompts and earlier agent manuals as historical data.

## New agent skills

Run `python scripts/find_learned.py --json` from the skill directory. Filter with an English or Chinese operation, case or function name. For one result, run `python scripts/find_learned.py --show ID` with the returned ID. Add `--library PATH` for another checkout or `--download` to allow downloading the relevant verified pack. The function is displayed with its original indentation. Names from the enclosing function must be supplied for reuse.

The index contains static extracts from recorded experiments. Its transfer tips describe checks to perform. Only direct measurements establish whether a revision helped. Review the original program and distinguish an intermediate trial from a selected result.
