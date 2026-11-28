"""Plan and re-check a re-inking pen route over a 3 × 3 printed grid patch.

The patch is a lattice of nine equally spaced grid points (three rows and three
columns).  Each horizontal or vertical neighbour pair is one candidate segment.
A segment is only part of the work when its midpoint has original detector
support and its blue excess reaches the printed-grid blue limit.  The solid
segments form an undirected graph; the pen route is the minimum-lift trail
decomposition of that graph, and no physical segment is traversed more than
twice.
"""

import heapq

import numpy as np

from .pen import blue_line, same_grid
from .spatial import image_points
from .values import InputError, integer, rounded, value_range


# ---------------------------------------------------------------------------
# Geometry and midpoint evidence
# ---------------------------------------------------------------------------

def patch_corners(frame, params):
    raw = image_points(params.get("points"), frame.shape, "Patch outer corners", 2, 2)
    x0, x1 = sorted((float(raw[0][0]), float(raw[1][0])))
    y0, y1 = sorted((float(raw[0][1]), float(raw[1][1])))
    if x1 - x0 < 6 or y1 - y0 < 6:
        raise InputError("Mark opposite outer grid points at least six native pixels apart.")
    return x0, y0, x1, y1


def lattice_points(corners):
    x0, y0, x1, y1 = corners
    xs = [x0 + (x1 - x0) * c / 2.0 for c in range(3)]
    ys = [y0 + (y1 - y0) * r / 2.0 for r in range(3)]
    return [[[xs[c], ys[r]] for c in range(3)] for r in range(3)]


def candidate_segments(lattice):
    segments = []
    for r in range(3):
        for c in range(2):
            segments.append({
                "segment": f"h{r}{c}", "orientation": "horizontal", "row": r, "column": c,
                "start": lattice[r][c], "end": lattice[r][c + 1],
            })
    for c in range(3):
        for r in range(2):
            segments.append({
                "segment": f"v{c}{r}", "orientation": "vertical", "column": c, "row": r,
                "start": lattice[r][c], "end": lattice[r + 1][c],
            })
    return segments


def midpoint_window(point, radius, shape):
    py, px = shape
    mx = int(round(point[0]))
    my = int(round(point[1]))
    return (slice(max(0, my - radius), min(py, my + radius + 1)),
            slice(max(0, mx - radius), min(px, mx + radius + 1)))


def measure_segments(frame, segments, threshold, radius, minimum_support):
    field = blue_line(frame.rgb)
    measured = []
    for item in segments:
        midpoint = [
            (item["start"][0] + item["end"][0]) / 2.0,
            (item["start"][1] + item["end"][1]) / 2.0,
        ]
        band = midpoint_window(midpoint, radius, frame.shape)
        valid = frame.valid[band]
        requested = int(valid.size)
        supported = int(valid.sum())
        ratio = supported / requested if requested else 0.0
        blue = float(field[band][valid].mean()) if supported else None
        has_evidence = ratio >= minimum_support
        solid = bool(has_evidence and blue is not None and blue >= threshold)
        measured.append({
            **item,
            "midpoint": [rounded(midpoint[0], 2), rounded(midpoint[1], 2)],
            "midpoint_native_pixels": supported,
            "midpoint_support": rounded(ratio, 4),
            "midpoint_blue_excess": rounded(blue, 6) if blue is not None else None,
            "measured": bool(has_evidence),
            "solid_blue": solid,
        })
    return measured, field


# ---------------------------------------------------------------------------
# Connected patch and minimum-lift pen route
# ---------------------------------------------------------------------------

def connected_patch(segment_rows):
    parent = {}

    def find(node):
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(a, b):
        parent[find(a)] = find(b)

    solid = [row for row in segment_rows if row["solid_blue"]]
    for row in solid:
        a = tuple(np.rint(row["start"]).astype(int).tolist())
        b = tuple(np.rint(row["end"]).astype(int).tolist())
        union(a, b)
    groups = {}
    for row in solid:
        key = find(tuple(np.rint(row["start"]).astype(int).tolist()))
        groups.setdefault(key, []).append(row["segment"])
    if not groups:
        raise InputError("No segment midpoint reaches the printed-grid blue limit; lower the limit or re-mark the patch.")
    chosen = sorted(groups.values(), key=lambda members: (-len(members), members[0]))[0]
    chosen_ids = set(chosen)
    for row in segment_rows:
        row["in_patch"] = row["segment"] in chosen_ids
    return solid, chosen_ids


def _shortest_paths(adjacency, source):
    frontier = [(0, source)]
    best = {source: (0, None)}
    while frontier:
        cost, node = heapq.heappop(frontier)
        if cost > best[node][0]:
            continue
        for neighbour, weight in adjacency[node]:
            proposed = cost + weight
            if proposed < best.get(neighbour, (np.inf, None))[0]:
                best[neighbour] = (proposed, node)
                heapq.heappush(frontier, (proposed, neighbour))
    return best


def _shortest_pairs(adjacency, odds):
    """Minimum-cost pairing of odd vertices using all-pairs shortest paths."""
    distances = {source: _shortest_paths(adjacency, source) for source in odds}
    memo = {}

    def pair(remaining):
        if not remaining:
            return 0.0, ()
        if remaining in memo:
            return memo[remaining]
        first = remaining[0]
        best_cost, best_pairs = np.inf, None
        for other in remaining[1:]:
            tail = tuple(v for v in remaining[1:] if v != other)
            tail_cost, tail_pairs = pair(tail)
            cost = distances[first][other][0] + tail_cost
            if cost < best_cost:
                best_cost = cost
                best_pairs = ((first, other),) + tail_pairs
        memo[remaining] = (best_cost, best_pairs)
        return memo[remaining]

    _, pairs = pair(tuple(sorted(odds)))
    return pairs


def _hierholzer(edges, start):
    incidence = {}
    for index, edge in enumerate(edges):
        incidence.setdefault(edge["a"], []).append(index)
        incidence.setdefault(edge["b"], []).append(index)
    used = [False] * len(edges)
    stack = [start]
    circuit = []
    while stack:
        node = stack[-1]
        edge_index = None
        while incidence.get(node):
            candidate = incidence[node].pop()
            if not used[candidate]:
                edge_index = candidate
                break
        if edge_index is None:
            stack.pop()
            continue
        edge = edges[edge_index]
        used[edge_index] = True
        other = edge["b"] if edge["a"] == node else edge["a"]
        stack.append(other)
        circuit.append((edge_index, other))
    if not all(used):
        raise RuntimeError("The pen route could not cover every selected segment.")
    return circuit


def plan_route(segment_rows, chosen_ids):
    vertices = set()
    adjacency = {}
    edges = []
    for row in segment_rows:
        if row["segment"] not in chosen_ids:
            continue
        a = tuple(np.rint(row["start"]).astype(int).tolist())
        b = tuple(np.rint(row["end"]).astype(int).tolist())
        vertices.update((a, b))
        adjacency.setdefault(a, []).append((b, 1))
        adjacency.setdefault(b, []).append((a, 1))
        edges.append({"id": row["segment"], "a": a, "b": b, "virtual": False})

    odds = sorted(v for v in vertices if len(adjacency[v]) % 2)

    # The caller selects one union-find component, but confirm reachability so a
    # malformed patch fails loudly instead of producing a partial pen route.
    seen = {min(vertices)}
    queue = [min(vertices)]
    while queue:
        node = queue.pop()
        for neighbour, _ in adjacency[node]:
            if neighbour not in seen:
                seen.add(neighbour)
                queue.append(neighbour)
    if seen != vertices:
        raise RuntimeError("The selected grid segments are not one connected patch.")

    if len(odds) == 2:
        # An Euler trail already exists between the two odd vertices: one stroke,
        # no lift, every segment exactly once.  Start Hierholzer at an odd vertex.
        start = odds[0]
        circuit = _hierholzer(edges, start)
        strokes = [([start] + [vertex for _, vertex in circuit],
                    [edges[i]["id"] for i, _ in circuit])]
        lifts = []
    elif not odds:
        # All degrees even: one closed Euler circuit, single stroke.
        start = min(vertices)
        circuit = _hierholzer(edges, start)
        strokes = [([start] + [vertex for _, vertex in circuit],
                    [edges[i]["id"] for i, _ in circuit])]
        lifts = []
    else:
        # Four or more odd vertices: pair them and add one virtual lift edge per
        # pair, making the graph Eulerian.  Traverse the resulting closed circuit
        # and start a new pen-down trail whenever a virtual lift edge is crossed.
        pairs = _shortest_pairs(adjacency, odds)
        augmented = list(edges)
        for index, (a, b) in enumerate(pairs):
            augmented.append({"id": f"lift{index}", "a": a, "b": b, "virtual": True})
        start = min(vertices)
        circuit = _hierholzer(augmented, start)

        # Walk the closed circuit once, cutting a new trail at every virtual
        # edge.  Keep every cut (even an empty one) so the number of trails stays
        # one greater than the number of virtual edges, then drop empties while
        # remembering the join across the closed start/end.
        raw_trails = []
        trail_vertices = [start]
        trail_edges = []
        for edge_index, vertex in circuit:
            edge = augmented[edge_index]
            if edge["virtual"]:
                raw_trails.append((trail_vertices, trail_edges))
                trail_vertices = [vertex]
                trail_edges = []
            else:
                trail_edges.append(edge["id"])
                trail_vertices.append(vertex)
        raw_trails.append((trail_vertices, trail_edges))

        # The circuit closes on itself: the last trail ends at the start vertex,
        # so it continues directly into the first trail without a pen lift.
        first_vertices, first_edges = raw_trails[0]
        last_vertices, last_edges = raw_trails[-1]
        ordered = ([(last_vertices + first_vertices[1:], last_edges + first_edges)]
                   + raw_trails[1:-1])
        strokes = [(verts, edge_ids) for verts, edge_ids in ordered if edge_ids]

        # Real pen lifts join consecutive finished strokes in drawing order.
        lifts = [
            {"lift": order, "from": [int(current[0][-1][0]), int(current[0][-1][1])],
             "to": [int(nxt[0][0][0]), int(nxt[0][0][1])]}
            for order, (current, nxt) in enumerate(zip(strokes, strokes[1:]), start=1)
        ]

    passage = {}
    for _, edge_ids in strokes:
        for segment_id in edge_ids:
            passage[segment_id] = passage.get(segment_id, 0) + 1
    if any(count > 2 for count in passage.values()):
        raise RuntimeError("A segment would be traced more than twice.")

    stroke_records = []
    for order, (vertices_in_stroke, edge_ids) in enumerate(strokes, start=1):
        steps = []
        for step_index, segment_id in enumerate(edge_ids, start=1):
            steps.append({
                "step": step_index, "segment": segment_id,
                "passage": passage[segment_id], "repeated": passage[segment_id] > 1,
            })
        stroke_records.append({
            "stroke": order,
            "pen_down": [int(vertices_in_stroke[0][0]), int(vertices_in_stroke[0][1])],
            "pen_up": [int(vertices_in_stroke[-1][0]), int(vertices_in_stroke[-1][1])],
            "closed": vertices_in_stroke[0] == vertices_in_stroke[-1],
            "grid_points": [[int(v[0]), int(v[1])] for v in vertices_in_stroke],
            "segments": edge_ids,
            "steps": steps,
            "repeated_segments": [segment_id for segment_id in edge_ids if passage[segment_id] > 1],
        })
    repeated_total = sum(count - 1 for count in passage.values())
    return {
        "strokes": stroke_records,
        "lifts": lifts,
        "passage": passage,
        "odd_vertices": [[int(vertex[0]), int(vertex[1])] for vertex in odds],
        "stroke_count": len(stroke_records),
        "pen_lifts": len(stroke_records) - 1,
        "repeated_segment_count": repeated_total,
        "single_stroke": len(stroke_records) == 1,
    }


def segment_records(segment_rows, route):
    passage = route["passage"]
    rows = []
    for row in segment_rows:
        rows.append({
            "segment": row["segment"], "orientation": row["orientation"],
            "grid_row": row["row"], "grid_column": row["column"],
            "start_xy": [rounded(v, 2) for v in row["start"]],
            "end_xy": [rounded(v, 2) for v in row["end"]],
            "midpoint_xy": row["midpoint"],
            "midpoint_native_pixels": row["midpoint_native_pixels"],
            "midpoint_support": row["midpoint_support"],
            "midpoint_blue_excess": row["midpoint_blue_excess"],
            "measured": row["measured"], "solid_blue": row["solid_blue"],
            "in_patch": row["in_patch"],
            "planned_passes": passage.get(row["segment"], 0),
        })
    return rows


def evidence_planes(frame, field, segment_rows, lattice, route):
    radius = 2
    support = np.zeros(frame.shape, dtype=bool)
    solid_mask = np.zeros(frame.shape, dtype=bool)
    repeated_mask = np.zeros(frame.shape, dtype=bool)
    lattice_mask = np.zeros(frame.shape, dtype=bool)
    for row in segment_rows:
        band = midpoint_window(row["midpoint"], radius, frame.shape)
        support[band] = True
        if row["solid_blue"]:
            solid_mask[band] = True
        if route["passage"].get(row["segment"], 0) > 1:
            repeated_mask[band] = True
    for grid_row in lattice:
        for x, y in grid_row:
            band = midpoint_window((x, y), 1, frame.shape)
            support[band] = True
            lattice_mask[band] = True
    main = np.where(frame.valid, field, np.nan).astype(np.float32)
    return {
        "main": main, "support": support, "selection": solid_mask,
        "path": repeated_mask, "edge": lattice_mask,
    }


# ---------------------------------------------------------------------------
# Public operations
# ---------------------------------------------------------------------------

def trace_ledger(frame, params):
    corners = patch_corners(frame, params)
    threshold = value_range(params.get("grid_blue_limit", .14), "Minimum printed grid blue excess", .005, .95)
    radius = integer(params.get("sample_radius_px", 2), "Midpoint sample half-span (px)", 0, 12)
    minimum_support = value_range(params.get("minimum_support", .5), "Midpoint minimum measured support", .05, 1)
    lattice = lattice_points(corners)
    segments = candidate_segments(lattice)
    segment_rows, field = measure_segments(frame, segments, threshold, radius, minimum_support)
    solid, chosen_ids = connected_patch(segment_rows)
    route = plan_route(segment_rows, chosen_ids)
    rows = segment_records(segment_rows, route)
    excluded = [row["segment"] for row in segment_rows if row["solid_blue"] and not row["in_patch"]]
    if route["single_stroke"]:
        cost = "One continuous stroke covers every segment; no pen lift and no repeated segment are needed."
    else:
        cost = (f"The graph has {len(route['odd_vertices'])} odd grid points, so one stroke cannot cover it; "
                f"the plan pays {route['pen_lifts']} pen lift(s). Every physical segment is still traced once.")
    report = {
        "title": "Printed grid trace ledger",
        "annotation": [[rounded(corners[0], 2), rounded(corners[1], 2)],
                       [rounded(corners[2], 2), rounded(corners[3], 2)]],
        "lattice_points": [[[rounded(x, 2), rounded(y, 2)] for x, y in grid_row] for grid_row in lattice],
        "segments": rows,
        "strokes": route["strokes"],
        "lifts": route["lifts"],
        "odd_vertices": route["odd_vertices"],
        "statistics": {
            "candidate_segments": len(segment_rows),
            "measured_segments": sum(row["measured"] for row in segment_rows),
            "solid_blue_segments": len(solid),
            "patch_segments": len(chosen_ids),
            "excluded_solid_segments": len(excluded),
            "stroke_count": route["stroke_count"],
            "pen_lifts": route["pen_lifts"],
            "repeated_segments": route["repeated_segment_count"],
            "single_stroke": route["single_stroke"],
        },
        "decision": {"usable": True, "reason": cost},
        "legend": "Solid-blue midpoint segments form one connected patch. Strokes list pen-down, every grid point reached and pen-up; repeated segments are flagged per step.",
        "guidance": {
            "grid": list(frame.shape), "scale_mm": frame.metadata.mm_per_pixel,
            "orientation": frame.metadata.orientation,
            "corners_xyxy": [rounded(v, 3) for v in corners],
            "grid_blue_limit": threshold, "sample_radius_px": radius,
            "minimum_support": minimum_support,
            "planned_segments": [
                {"segment": row["segment"], "planned_passes": route["passage"].get(row["segment"], 1)}
                for row in segment_rows if row["in_patch"]
            ],
            "stroke_order": route["strokes"],
        },
    }
    arrays = evidence_planes(frame, field, segment_rows, lattice, route)
    return report, arrays


def _ink_references(params):
    single = value_range(params.get("single_pass_ink", .26), "One-pass blue ink sample", -.9, .95)
    double = value_range(params.get("double_pass_ink", .60), "Two-pass blue ink sample", -.9, .95)
    tolerance = value_range(params.get("ink_tolerance", .12), "Blue ink sample tolerance", .0005, .9)
    if double <= single:
        raise InputError("The two-pass blue ink sample must carry more blue excess than the one-pass sample.")
    if double - single <= 2 * tolerance:
        raise InputError("Separate the one-pass and two-pass ink samples by more than twice the tolerance so the bands stay distinct.")
    return single, double, tolerance


def trace_repeat(frame, params):
    saved = params.get("grid_trace_finding")
    if saved is not None:
        same_grid(frame, saved)
        corners = tuple(saved["corners_xyxy"])
        threshold = saved["grid_blue_limit"]
        radius = integer(saved["sample_radius_px"], "Saved midpoint half-span", 0, 12)
        minimum_support = saved["minimum_support"]
        planned = {item["segment"]: int(item["planned_passes"]) for item in saved["planned_segments"]}
        saved_strokes = saved["stroke_order"]
    else:
        report, _ = trace_ledger(frame, params)
        guide = report["guidance"]
        corners = tuple(guide["corners_xyxy"])
        threshold = guide["grid_blue_limit"]
        radius = guide["sample_radius_px"]
        minimum_support = guide["minimum_support"]
        planned = {item["segment"]: int(item["planned_passes"]) for item in guide["planned_segments"]}
        saved_strokes = guide["stroke_order"]

    single, double, tolerance = _ink_references(params)
    lattice = lattice_points(corners)
    segments = [row for row in candidate_segments(lattice) if row["segment"] in planned]
    segment_rows, field = measure_segments(frame, segments, threshold, radius, minimum_support)

    confirmed_mask = np.zeros(frame.shape, dtype=bool)
    mismatch_mask = np.zeros(frame.shape, dtype=bool)
    pending_mask = np.zeros(frame.shape, dtype=bool)
    solid_mask = np.zeros(frame.shape, dtype=bool)
    support = np.zeros(frame.shape, dtype=bool)
    lattice_mask = np.zeros(frame.shape, dtype=bool)

    counts = {"confirmed": 0, "mismatch": 0, "ambiguous": 0, "unmeasured": 0}
    rows = []
    for row in segment_rows:
        band = midpoint_window(row["midpoint"], radius, frame.shape)
        support[band] = True
        band_solid = row["solid_blue"]
        if band_solid:
            solid_mask[band] = True
        reading = row["midpoint_blue_excess"]
        planned_passes = planned[row["segment"]]
        if reading is None or not row["measured"]:
            verdict = "pending"
            reason = "unmeasured"
            counts["unmeasured"] += 1
            pending_mask[band] = True
        else:
            near_single = abs(reading - single) <= tolerance
            near_double = abs(reading - double) <= tolerance
            near_planned = near_single if planned_passes == 1 else near_double
            near_other = near_double if planned_passes == 1 else near_single
            if near_planned and not near_other:
                verdict = "confirmed"
                reason = f"matches {planned_passes}-pass ink sample"
                counts["confirmed"] += 1
                confirmed_mask[band] = True
            elif near_other and not near_planned:
                verdict = "mismatch"
                reason = "matches the other pass-count ink sample"
                counts["mismatch"] += 1
                mismatch_mask[band] = True
            else:
                verdict = "pending"
                reason = "both ink bands fit" if (near_single and near_double) else "outside both ink bands"
                counts["ambiguous"] += 1
                pending_mask[band] = True
        rows.append({
            "segment": row["segment"], "orientation": row["orientation"],
            "grid_row": row["row"], "grid_column": row["column"],
            "midpoint_xy": row["midpoint"],
            "midpoint_native_pixels": row["midpoint_native_pixels"],
            "midpoint_support": row["midpoint_support"],
            "midpoint_blue_excess": reading,
            "solid_blue": band_solid, "planned_passes": planned_passes,
            "verdict": verdict, "verdict_reason": reason,
        })

    for grid_row in lattice:
        for x, y in grid_row:
            band = midpoint_window((x, y), 1, frame.shape)
            support[band] = True
            lattice_mask[band] = True

    # Keep the legacy row-by-row printed ink tally over the patch rectangle.
    from .gridpaper import row_counts
    x0, y0, x1, y1 = (int(round(v)) for v in corners)
    region = np.zeros(frame.shape, dtype=bool)
    region[y0:y1 + 1, x0:x1 + 1] = True
    grid_rows = row_counts(field, frame.valid, region, threshold, y_start=y0)

    blocking = []
    if counts["mismatch"]:
        blocking.append(f"{counts['mismatch']} segment(s) contradict the planned pass count.")
    if counts["ambiguous"]:
        blocking.append(f"{counts['ambiguous']} segment(s) fit both ink samples or neither band.")
    if counts["unmeasured"]:
        blocking.append(f"{counts['unmeasured']} segment midpoint(s) lack original measurements.")
    usable = not blocking
    report = {
        "title": "Printed grid trace repeat",
        "annotation": [[rounded(corners[0], 2), rounded(corners[1], 2)],
                       [rounded(corners[2], 2), rounded(corners[3], 2)]],
        "segments": rows,
        "grid_rows": grid_rows,
        "strokes": saved_strokes,
        "statistics": {
            "planned_segments": len(rows),
            "confirmed_segments": counts["confirmed"],
            "mismatch_segments": counts["mismatch"],
            "ambiguous_segments": counts["ambiguous"],
            "unmeasured_segments": counts["unmeasured"],
            "planned_strokes": len(saved_strokes),
            "planned_pen_lifts": max(0, len(saved_strokes) - 1),
            "single_pass_ink": rounded(single, 5),
            "double_pass_ink": rounded(double, 5),
            "ink_tolerance": rounded(tolerance, 5),
        },
        "decision": {
            "usable": usable,
            "reason": "Every segment midpoint matches its planned pass count." if usable else " ".join(blocking),
        },
        "legend": "Only segment midpoint blue ink is checked; pen lifts are never inferred from the photograph. Row-by-row printed ink counts are retained separately.",
    }
    arrays = {
        "main": np.where(frame.valid, field, np.nan).astype(np.float32),
        "support": support, "selection": confirmed_mask, "unusual": mismatch_mask,
        "uncertain": pending_mask, "blue_trace": solid_mask, "edge": lattice_mask,
    }
    return report, arrays
