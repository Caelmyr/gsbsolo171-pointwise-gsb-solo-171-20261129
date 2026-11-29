"""Transcribe multi-channel dot strips and check separate-channel replay paper.

The bench stamps every sliding shaft with the same dark ink onto one ruled
grid.  When two shafts share a cell only one dot is visible, so a transcription
is a joint assignment of every shaft to one observed dot per beat that:

* keeps every shaft on an actually inked grid cell for every beat,
* respects the reading range, the per-beat maximum row movement and the
  maximum difference between two consecutive directed movements,
* covers every observed dot exactly once across all shafts.

The replay paper gives each shaft its own band; the adopted channel table is
re-checked band by band on that independent photograph.
"""
import numpy as np

from .colour import luminance_from_frame
from .cover import share
from .pen import same_grid
from .values import InputError, integer, rounded, sequence, value_range

SEARCH_NODE_LIMIT = 2_000_000


def _origin_point(frame, params):
    raw = params.get("points")
    height, width = frame.shape
    if raw is None:
        return [round(width * 0.18, 3), round(height * 0.5, 3)]
    points = sequence(raw, "Grid origin point", 1, 24)
    coords = points[0]
    if not isinstance(coords, (list, tuple)) or len(coords) != 2:
        raise InputError("Mark the centre of the first-beat, zero-row grid cell.")
    x = value_range(coords[0], "Grid origin column", -0.5, width - 0.5)
    y = value_range(coords[1], "Grid origin row", -0.5, height - 0.5)
    return [x, y]


def _grid_spec(frame, params, saved=None):
    source = saved or params
    origin = _origin_point(frame, params) if saved is None else list(
        sequence(saved.get("origin"), "Saved grid origin", 2, 2)
    )
    column_pitch = value_range(source.get("column_pitch", 18), "Column pitch in detector pixels", 1, 400)
    row_pitch = value_range(source.get("row_pitch", 16), "Row pitch in detector pixels", 1, 400)
    beats = integer(source.get("beats"), "Number of beats", 1, 400)
    low_row = integer(source.get("reading_low"), "Lowest readable row", -400, 400)
    high_row = integer(source.get("reading_high"), "Highest readable row", low_row, 400)
    if high_row == low_row:
        raise InputError("Give a reading range with at least two rows.")
    shaft_count = integer(source.get("shaft_count"), "Number of sliding shafts", 1, 40)
    radius = integer(source.get("cell_radius_px", 4), "Grid-cell half-span in pixels", 1, 60)
    if radius * 2 >= min(column_pitch, row_pitch):
        raise InputError("The cell half-span must stay inside one grid pitch.")
    threshold = value_range(source.get("pen_dark_limit", 0.28), "Dark pen threshold", 0.01, 0.9)
    return {
        "origin": origin, "column_pitch": column_pitch, "row_pitch": row_pitch, "beats": beats,
        "reading_low": low_row, "reading_high": high_row, "shaft_count": shaft_count,
        "cell_radius_px": radius, "pen_dark_limit": threshold,
    }


def _motion_limits(params, saved=None):
    source = saved if saved is not None else params
    max_move = integer(source.get("max_row_move"), "Maximum row movement per beat", 0, 400)
    max_delta = integer(
        source.get("max_move_difference"), "Maximum difference between consecutive movements", 0, 400
    )
    return max_move, max_delta


def _cell_centre(spec, beat, row):
    x = spec["origin"][0] + (beat - 1) * spec["column_pitch"]
    y = spec["origin"][1] - row * spec["row_pitch"]
    return x, y


def _cell_window(centre, radius, shape):
    x, y = centre
    x0 = max(0, int(np.rint(x)) - radius)
    x1 = min(shape[1] - 1, int(np.rint(x)) + radius)
    y0 = max(0, int(np.rint(y)) - radius)
    y1 = min(shape[0] - 1, int(np.rint(y)) + radius)
    return x0, x1, y0, y1


def observe_grid(frame, spec):
    """Read every grid cell in the reading range with the original dark limit."""
    light, valid = luminance_from_frame(frame)
    height, width = frame.shape
    rows = list(range(spec["reading_low"], spec["reading_high"] + 1))
    radius = spec["cell_radius_px"]
    threshold = spec["pen_dark_limit"]
    cells = {}
    missing = []
    full_count = 0
    observed_count = 0
    inked_count = 0
    for beat in range(1, spec["beats"] + 1):
        for row in rows:
            x, y = _cell_centre(spec, beat, row)
            x0, x1, y0, y1 = _cell_window((x, y), radius, frame.shape)
            if x0 > x1 or y0 > y1:
                missing.append({"beat": beat, "row": row, "reason": "cell centre lies outside the photograph"})
                continue
            window_valid = valid[y0 : y1 + 1, x0 : x1 + 1]
            expected = window_valid.size
            measured = int(window_valid.sum())
            full_count += expected
            observed_count += measured
            if measured == 0:
                missing.append({"beat": beat, "row": row, "reason": "no measured detector pixels in this cell"})
                continue
            field = light[y0 : y1 + 1, x0 : x1 + 1]
            dark_here = window_valid & (field <= threshold)
            if not dark_here.any():
                cells[(beat, row)] = {
                    "beat": beat, "row": row, "centre_x": rounded(x, 3), "centre_y": rounded(y, 3),
                    "measured_pixels": measured, "expected_pixels": expected, "inked": False,
                    "darkest_row": None, "darkest_luma": rounded(float(np.nanmin(field[window_valid])), 6),
                }
                continue
            inked_count += 1
            local_y, local_x = np.nonzero(dark_here)
            darkest = float(field[local_y, local_x].min())
            darkest_rows = local_y[field[local_y, local_x] == darkest]
            chosen_y = int(darkest_rows[np.argmin(np.abs(darkest_rows - (y - y0)))]) + y0
            cells[(beat, row)] = {
                "beat": beat, "row": row, "centre_x": rounded(x, 3), "centre_y": rounded(y, 3),
                "measured_pixels": measured, "expected_pixels": expected, "inked": True,
                "darkest_row": chosen_y, "darkest_luma": rounded(darkest, 6),
            }
    return cells, missing, {"full": full_count, "observed": observed_count, "inked": inked_count, "rows": rows,
                           "light": light, "valid": valid}


def _parse_slips(params, shaft_count, beats, low_row, high_row):
    slips = sequence(params.get("check_slips", []), "Old check slips", 0, 4)
    parsed = []
    seen_labels = set()
    for index, entry in enumerate(slips):
        if not isinstance(entry, dict):
            raise InputError("Each old check slip must carry a label and a list of claims.")
        label = str(entry.get("label") or f"slip {index + 1}").strip()[:40] or f"slip {index + 1}"
        if label in seen_labels:
            raise InputError(f"Check slip labels must be distinct; duplicate label {label!r}.")
        seen_labels.add(label)
        raw_claims = sequence(entry.get("claims", []), f"Claims on {label}", 1, 2000)
        claims = {}
        for claim in raw_claims:
            if not isinstance(claim, dict):
                raise InputError(f"Each claim on {label} needs shaft, beat and row values.")
            shaft = integer(claim.get("shaft"), f"{label} claim shaft", 1, shaft_count)
            beat = integer(claim.get("beat"), f"{label} claim beat", 1, beats)
            row = integer(claim.get("row"), f"{label} claim row", low_row, high_row)
            previous = claims.get((shaft, beat))
            if previous is not None and previous != row:
                raise InputError(f"{label} contradicts itself for shaft {shaft} at beat {beat}.")
            claims[(shaft, beat)] = row
        parsed.append({"label": label, "claims": claims})
    return parsed


def _first_rows(params, spec):
    raw = sequence(params.get("first_rows"), "First-beat rows of the shafts", spec["shaft_count"], spec["shaft_count"])
    rows = [integer(value, f"First-beat row for shaft {i + 1}", spec["reading_low"], spec["reading_high"])
            for i, value in enumerate(raw)]
    if len(set(rows)) != len(rows):
        raise InputError("At the first beat every shaft occupies its own row; first-beat rows must be distinct.")
    return rows


def solve_transcription(spec, first_rows, max_move, max_delta, cells, slips):
    """Joint backtracking assignment with exact dot cover and slip preference."""
    shaft_count = spec["shaft_count"]
    beats = spec["beats"]
    inked_sets = []
    for beat in range(1, beats + 1):
        present = frozenset(row for (b, row) in cells if b == beat and cells[(b, row)]["inked"])
        if len(present) > shaft_count:
            raise InputError(
                f"Beat {beat} shows {len(present)} inked cells but only {shaft_count} shafts can stamp one dot each."
            )
        inked_sets.append(present)
    for shaft, row in enumerate(first_rows, start=1):
        if row not in inked_sets[0]:
            raise InputError(
                f"Shaft {shaft} is declared on row {row} at the first beat, but that cell has no original dark dot."
            )

    # Per-shaft/per-beat ordered row options: check-slip row first, then rows
    # nearest the first-beat position, then ascending row order.
    claim_at = {}
    for slip in slips:
        for key, row in slip["claims"].items():
            claim_at.setdefault(key, {})
            claim_at[key][row] = claim_at[key].get(row, 0) + 1
    priority = {}
    for shaft in range(1, shaft_count + 1):
        for beat in range(1, beats + 1):
            claimed = claim_at.get((shaft, beat), {})
            priority[(shaft, beat)] = sorted(
                inked_sets[beat - 1],
                key=lambda row: (
                    0 if row in claimed else 1,
                    -claimed.get(row, 0),
                    abs(row - (first_rows[shaft - 1] if beat == 1 else 0)),
                    row,
                ),
            )
    # Claim opportunities still open from the next beat onward (beat is 1-based).
    suffix_claims = [0] * (beats + 2)
    for beat in range(beats, 0, -1):
        suffix_claims[beat] = suffix_claims[beat + 1] + sum(
            len(claim_at.get((shaft, beat), {})) for shaft in range(1, shaft_count + 1)
        )

    nodes = 0
    truncated = False
    best = None
    best_score = None
    best_movement = None
    solution_count = 0
    use_branch_bound = bool(claim_at)

    def movement_of(table):
        return sum(
            abs(table[shaft][beat] - table[shaft][beat - 1])
            for shaft in range(shaft_count)
            for beat in range(1, beats)
        )

    def legal_row(shaft_index, beat, row, previous_rows):
        # previous_rows holds beats 1..beat-1; the last entry is the prior beat.
        previous = previous_rows[shaft_index][-1]
        move = row - previous
        if abs(move) > max_move:
            return False
        if beat >= 3 and abs(move - (previous - previous_rows[shaft_index][-2])) > max_delta:
            return False
        return True

    def beat_assignments(beat, previous_rows):
        """Per-shaft rows for one beat whose row set equals the observed dots.

        Two shafts may share a cell: only one dot is visible, so the chosen
        row set has to match the inked cells, not the shaft count.
        """
        results = []
        chosen = {}

        def build(shaft_index):
            if shaft_index == shaft_count:
                if set(chosen.values()) == inked_sets[beat - 1]:
                    results.append(dict(chosen))
                return
            for row in priority[(shaft_index + 1, beat)]:
                if not legal_row(shaft_index, beat, row, previous_rows):
                    continue
                chosen[shaft_index] = row
                build(shaft_index + 1)
                del chosen[shaft_index]

        build(0)
        return results

    def assignment_score(assignment, beat):
        return sum(
            claim_at.get((shaft, beat), {}).get(assignment[shaft - 1], 0)
            for shaft in range(1, shaft_count + 1)
        )

    def recurse(beat, table, matched_so_far):
        nonlocal nodes, best, best_score, best_movement, solution_count, truncated
        nodes += 1
        if nodes > SEARCH_NODE_LIMIT:
            truncated = True
            return
        if use_branch_bound and best_score is not None and matched_so_far + suffix_claims[beat + 1] < best_score:
            return
        candidates = beat_assignments(beat, table)
        if use_branch_bound:
            candidates.sort(key=lambda item: -assignment_score(item, beat))
        for assignment in candidates:
            gained = assignment_score(assignment, beat)
            next_table = [table[shaft] + [assignment[shaft]] for shaft in range(shaft_count)]
            score = matched_so_far + gained
            if beat == beats:
                movement = movement_of(next_table)
                solution_count += 1
                if best_score is None or score > best_score or (
                    score == best_score and movement < best_movement
                ):
                    best_score = score
                    best_movement = movement
                    best = next_table
                if not use_branch_bound:
                    return
                continue
            recurse(beat + 1, next_table, score)
            if truncated or best is not None:
                return

    if set(first_rows) != inked_sets[0]:
        raise InputError(
            "The first-beat shaft rows do not match the dark dots observed in the first beat column."
        )
    initial_score = sum(
        claim_at.get((shaft, 1), {}).get(first_rows[shaft - 1], 0)
        for shaft in range(1, shaft_count + 1)
    )
    first_beat_rows = [[row] for row in first_rows]
    if beats == 1:
        best = [list(first_rows)]
        best_score = initial_score
        best_movement = 0
        solution_count = 1
    else:
        recurse(2, first_beat_rows, initial_score)
        if best is None:
            if truncated:
                raise InputError(
                    "The search reached its safety limit without settling the channel table; "
                    "tighten the movement limits or add more confirmed check-slip claims."
                )
            raise InputError(
                "No channel table covers every observed dot while satisfying the first-beat rows and movement limits."
            )
    return best, solution_count, truncated


def channel_ledger(frame, params):
    spec = _grid_spec(frame, params)
    max_move, max_delta = _motion_limits(params)
    first_rows = _first_rows(params, spec)
    slips = _parse_slips(params, spec["shaft_count"], spec["beats"], spec["reading_low"], spec["reading_high"])
    cells, missing, observed = observe_grid(frame, spec)
    if missing:
        preview = "; ".join(f"beat {item['beat']} row {item['row']} ({item['reason']})" for item in missing[:8])
        raise InputError(
            f"Rescan the card before transcription: {len(missing)} grid cell(s) cannot be read. First gaps: {preview}."
        )
    table, solution_count, truncated = solve_transcription(spec, first_rows, max_move, max_delta, cells, slips)

    # Exact-cover verification against the original dark dots.
    expected_dots = {(b, row) for (b, row), cell in cells.items() if cell["inked"]}
    assigned = {(beat + 1, row) for shaft_rows in table for beat, row in enumerate(shaft_rows)}
    if assigned != expected_dots:
        raise InputError("The internal transcription does not match the observed dots; nothing was recorded.")

    channel_rows = []
    for shaft, shaft_rows in enumerate(table, start=1):
        movements = [None] + [shaft_rows[beat] - shaft_rows[beat - 1] for beat in range(1, spec["beats"])]
        channel_rows.append({
            "shaft": shaft,
            "rows": shaft_rows,
            "movements": movements,
            "largest_move": max(abs(move) for move in movements if move is not None) if spec["beats"] > 1 else 0,
        })

    slip_checks = []
    withdrawn = []
    for slip in slips:
        kept = [(shaft, beat, row) for (shaft, beat), row in slip["claims"].items()
                if table[shaft - 1][beat - 1] == row]
        conflicts = [
            {"shaft": shaft, "beat": beat, "slip_row": row, "transcribed_row": table[shaft - 1][beat - 1]}
            for (shaft, beat), row in slip["claims"].items()
            if table[shaft - 1][beat - 1] != row
        ]
        usable = not conflicts
        if not usable:
            withdrawn.append(slip["label"])
        slip_checks.append({
            "label": slip["label"], "claims": len(slip["claims"]), "retained_claims": len(kept),
            "conflicting_claims": len(conflicts), "status": "retained" if usable else "withdrawn",
            "conflicts": conflicts,
        })

    beat_rows = []
    for beat in range(1, spec["beats"] + 1):
        present = sorted(row for (b, row) in expected_dots if b == beat)
        beat_rows.append({
            "beat": beat, "column": rounded(_cell_centre(spec, beat, 0)[0], 3),
            "inked_rows": present, "dot_count": len(present),
            "assigned_shafts": [shaft for shaft, rows in enumerate(table, start=1) if rows[beat - 1] in present],
        })

    support = np.zeros(frame.shape, dtype=bool)
    selection = np.zeros(frame.shape, dtype=bool)
    radius = spec["cell_radius_px"]
    for (beat, row), cell in cells.items():
        x, y = _cell_centre(spec, beat, row)
        x0, x1, y0, y1 = _cell_window((x, y), radius, frame.shape)
        support[y0 : y1 + 1, x0 : x1 + 1] = True
    # Pixels inside a grid cell but outside measured detector support.
    uncertain = support & ~observed["valid"]
    support &= observed["valid"]
    light = observed["light"]
    for beat, row in sorted(expected_dots):
        x, y = _cell_centre(spec, beat, row)
        x0, x1, y0, y1 = _cell_window((x, y), radius, frame.shape)
        window = np.s_[y0 : y1 + 1, x0 : x1 + 1]
        selection[window] |= observed["valid"][window] & (light[window] <= spec["pen_dark_limit"])

    guidance = {
        "grid": list(frame.shape), "scale_mm": frame.metadata.mm_per_pixel,
        "orientation": frame.metadata.orientation,
        "origin": [rounded(value, 3) for value in spec["origin"]],
        "column_pitch": spec["column_pitch"], "row_pitch": spec["row_pitch"],
        "beats": spec["beats"], "reading_low": spec["reading_low"], "reading_high": spec["reading_high"],
        "shaft_count": spec["shaft_count"], "cell_radius_px": spec["cell_radius_px"],
        "pen_dark_limit": spec["pen_dark_limit"], "max_row_move": max_move, "max_move_difference": max_delta,
        "first_rows": first_rows, "channel_table": table,
    }
    report = {
        "title": "Multi-channel dot strip transcription",
        "annotation": [spec["origin"]],
        "statistics": {
            "shafts": spec["shaft_count"], "beats": spec["beats"],
            "grid_cells_checked": len(cells), "observed_dark_dots": len(expected_dots),
            "assigned_dot_positions": len(assigned),
            "solutions_evaluated": solution_count,
            "search_reached_limit": truncated,
            "retained_slips": sum(1 for item in slip_checks if item["status"] == "retained"),
            "withdrawn_slips": len(withdrawn),
            "grid_native_coverage": share(observed["observed"], observed["full"]),
        },
        "channels": channel_rows,
        "beat_observations": beat_rows,
        "slip_checks": slip_checks,
        "withdrawn_slips": withdrawn,
        "guidance": guidance,
        "legend": "Each shaft lands on one original dark dot per beat and together the channels cover every dot exactly once.",
    }
    return report, {"main": np.where(support, light, np.nan), "support": support,
                    "selection": selection, "uncertain": uncertain}


def _replay_bands(params, spec):
    raw = sequence(params.get("replay_bands"), "Replay band assignments", 1, spec["shaft_count"])
    bands = []
    seen_shafts = set()
    for index, entry in enumerate(raw):
        if not isinstance(entry, dict):
            raise InputError("Each replay band needs a shaft number, first-beat column and zero-row centre.")
        shaft = integer(entry.get("shaft"), f"Replay band {index + 1} shaft", 1, spec["shaft_count"])
        if shaft in seen_shafts:
            raise InputError(f"Shaft {shaft} is assigned to more than one replay band.")
        seen_shafts.add(shaft)
        first_column = value_range(entry.get("first_column"), f"Band {index + 1} first-beat column", 0, 4095)
        zero_row = value_range(entry.get("zero_row"), f"Band {index + 1} zero row", 0, 4095)
        bands.append({"shaft": shaft, "first_column": first_column, "zero_row": zero_row})
    return bands


def channel_replay(frame, params):
    saved = params.get("channel_finding")
    if saved is None:
        raise InputError("Open an adopted multi-channel transcription finding before replaying the bands.")
    same_grid(frame, saved)
    spec = _grid_spec(frame, {}, saved=saved)
    max_move, max_delta = _motion_limits({}, saved=saved)
    table = saved.get("channel_table")
    if not isinstance(table, list) or len(table) != spec["shaft_count"]:
        raise InputError("The saved transcription does not contain a usable channel table.")
    first_rows = sequence(saved.get("first_rows"), "Saved first-beat rows", spec["shaft_count"], spec["shaft_count"])
    bands = _replay_bands(params, spec)
    light, valid = luminance_from_frame(frame)
    radius = spec["cell_radius_px"]
    threshold = spec["pen_dark_limit"]

    support = np.zeros(frame.shape, dtype=bool)
    selection = np.zeros(frame.shape, dtype=bool)
    uncertain = np.zeros(frame.shape, dtype=bool)
    discrepancies = []
    pending = []
    band_summaries = []
    observed_sequences = {}

    for band_index, band in enumerate(bands, start=1):
        shaft = band["shaft"]
        expected_rows = table[shaft - 1]
        observed_rows = []
        band_pending = 0
        band_conflicts = 0
        for beat in range(1, spec["beats"] + 1):
            expected_row = expected_rows[beat - 1]
            x = band["first_column"] + (beat - 1) * spec["column_pitch"]
            cx = int(round(x))
            x0, x1 = max(0, cx - radius), min(frame.shape[1] - 1, cx + radius)
            if x0 > x1:
                pending.append({"shaft": shaft, "band": band_index, "beat": beat,
                                "expected_row": expected_row, "reason": "beat column lies outside the photograph"})
                observed_rows.append(None)
                band_pending += 1
                continue
            expected_y = band["zero_row"] - expected_row * spec["row_pitch"]
            ex0, ex1, ey0, ey1 = _cell_window((x, expected_y), radius, frame.shape)
            expected_window = np.s_[ey0 : ey1 + 1, ex0 : ex1 + 1]
            support[:, x0 : x1 + 1] |= valid[:, x0 : x1 + 1]
            # The whole reading range is one shaft's own band on replay paper.
            top = int(round(band["zero_row"] - spec["reading_high"] * spec["row_pitch"]))
            bottom = int(round(band["zero_row"] - spec["reading_low"] * spec["row_pitch"]))
            top, bottom = max(0, top), min(frame.shape[0] - 1, bottom)
            if not valid[expected_window].any():
                uncertain[expected_window] = True
                pending.append({"shaft": shaft, "band": band_index, "beat": beat,
                                "expected_row": expected_row,
                                "reason": "the expected grid cell has no measured pixels; rescan this column before the row can be checked"})
                observed_rows.append(None)
                band_pending += 1
                continue
            window = np.s_[top : bottom + 1, x0 : x1 + 1]
            field = light[window]
            dark_here = valid[window] & (field <= threshold)
            if not dark_here.any():
                observed_rows.append(None)
                discrepancies.append({"shaft": shaft, "beat": beat, "expected_row": expected_row,
                                       "seen_row": None, "kind": "missing ink anywhere in this band column"})
                band_conflicts += 1
                continue
            local_y, local_x = np.nonzero(dark_here)
            darkest = float(field[local_y, local_x].min())
            centre_rows = local_y[field[local_y, local_x] == darkest] + top
            pixel_y = int(centre_rows[np.argmin(np.abs(centre_rows - expected_y))])
            selection[pixel_y, x0 : x1 + 1] = valid[pixel_y, x0 : x1 + 1] & (
                light[pixel_y, x0 : x1 + 1] <= threshold
            )
            seen_row = int(round((band["zero_row"] - pixel_y) / spec["row_pitch"]))
            observed_rows.append(seen_row)
            if seen_row != expected_row:
                discrepancies.append({"shaft": shaft, "beat": beat, "expected_row": expected_row,
                                       "seen_row": seen_row, "kind": "wrong row"})
                band_conflicts += 1
        observed_sequences[shaft] = observed_rows
        band_summaries.append({
            "band": band_index, "shaft": shaft,
            "first_column": rounded(band["first_column"], 3), "zero_row": rounded(band["zero_row"], 3),
            "beats_checked": spec["beats"] - band_pending, "pending_rescan": band_pending,
            "row_conflicts": band_conflicts,
        })

    # A whole band following another channel's table is evidence of a wrong
    # shaft label. The match has to be the majority of readable beats and clearly
    # stronger than the labelled shaft, so isolated coincidences are not reported.
    for band in bands:
        shaft = band["shaft"]
        seen = observed_sequences[shaft]
        comparable = [(beat, row) for beat, row in enumerate(seen, start=1) if row is not None]
        if not comparable:
            continue
        label_matches = sum(1 for beat, row in comparable if table[shaft - 1][beat - 1] == row)
        for other in range(1, spec["shaft_count"] + 1):
            if other == shaft:
                continue
            other_matches = sum(1 for beat, row in comparable if table[other - 1][beat - 1] == row)
            if other_matches > len(comparable) // 2 and other_matches > label_matches:
                discrepancies.append({
                    "shaft": shaft, "beat": None, "expected_row": None, "seen_row": None,
                    "kind": (f"wrong shaft: readable beats follow shaft {other} "
                             f"({other_matches}/{len(comparable)}) rather than shaft {shaft} ({label_matches}/{len(comparable)})"),
                })

    support &= valid
    report = {
        "title": "Separate-channel strip replay check",
        "annotation": [[rounded(b["first_column"], 3), rounded(b["zero_row"], 3)] for b in bands],
        "statistics": {
            "bands_checked": len(bands), "beats_per_band": spec["beats"],
            "row_conflicts": sum(1 for item in discrepancies if item["kind"] == "wrong row"),
            "wrong_shaft_bands": sum(1 for item in discrepancies if item["kind"].startswith("wrong shaft")),
            "missing_ink_cells": sum(1 for item in discrepancies if item["kind"].startswith("missing ink")),
            "cells_pending_rescan": len(pending),
            "replay_native_coverage": share(int(support.sum()), int((support | uncertain).sum())),
        },
        "band_summaries": band_summaries,
        "discrepancies": discrepancies,
        "pending_rescan": pending,
        "legend": "Band by band the replay paper is read on the same grid pitches and original dark ink threshold.",
    }
    return report, {"main": np.where(support, light, np.nan), "support": support,
                    "selection": selection, "uncertain": uncertain}
