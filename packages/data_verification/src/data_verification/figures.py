"""Heatmap figures of the coverage grids.

``verify`` writes ``<store>/figures/<spec>__<object>.png``: one figure per
requirement, episodes per cell (red = fewer than the minimum). ``compare``
writes ``<store>/figures/compare/<spec>__<rollout>__<object>.png``: the same
plus the rollout runs per cell (colour = success rate, grey = no runs); cells
outside the area that runs started in are drawn too.
"""

from __future__ import annotations

from pathlib import Path

from .axes.image_augmentation.coverage import LightingCheck, LightingComparison
from .axes.object_pose.compare import ObjectPositionComparison
from .axes.object_pose.coverage import ObjectPositionCheck

ANNOTATE_MAX = 12
BELOW, COVERED, UNSAMPLED = "#e8a0a0", "#6bb26b", "#dddddd"

# One cell: (x0, x1, y0, y1, ...values)
Rect = tuple[float, float, float, float]


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _draw(ax, rects: list[Rect], colors: list, texts: list[str] | None, inside: Rect, labels: tuple[str, str]) -> None:
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Rectangle

    patches = [Rectangle((x0, y0), x1 - x0, y1 - y0) for x0, x1, y0, y1 in rects]
    ax.add_collection(PatchCollection(patches, facecolors=colors, edgecolors="white" if len(rects) <= 2500 else "none", linewidths=0.4))
    x0, x1, y0, y1 = (min(r[0] for r in rects), max(r[1] for r in rects), min(r[2] for r in rects), max(r[3] for r in rects))
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.add_patch(Rectangle((inside[0], inside[2]), inside[1] - inside[0], inside[3] - inside[2], fill=False, edgecolor="black", linewidth=1.2))
    if texts:
        from matplotlib.colors import to_rgb

        for (left, right, low, high), text, fill in zip(rects, texts, colors):
            r, g, b = to_rgb(fill)
            ink = "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.5 else "black"
            ax.text(
                (left + right) / 2, (low + high) / 2, text, ha="center", va="center",
                fontsize=12 if len(rects) <= 9 else 8, color=ink,
            )
        if len(rects) <= 9:
            ax.set_xticks(sorted({x for rect in rects for x in rect[:2]}))
            ax.set_yticks(sorted({y for rect in rects for y in rect[2:]}))
    ax.set_xlabel(labels[0])
    ax.set_ylabel(labels[1])


def _count_color(n: int, minimum: int, top: int):
    from matplotlib import colormaps

    if n < minimum:
        return BELOW
    return colormaps["Greens"](0.35 + 0.45 * min(1.0, (n - minimum) / max(1, top - minimum)))


def _rate_color(runs: int, successes: int):
    from matplotlib import colormaps

    return UNSAMPLED if runs == 0 else colormaps["RdYlGn"](successes / runs)


def _rate_colorbar(fig, ax) -> None:
    from matplotlib import colormaps
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    bar = fig.colorbar(ScalarMappable(Normalize(0, 1), colormaps["RdYlGn"]), ax=ax, fraction=0.046, pad=0.04)
    bar.set_label("rollout success rate (grey = no runs)")


def _count_colorbar(fig, ax, minimum: int, top: int) -> None:
    import numpy as np
    from matplotlib import colormaps
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import BoundaryNorm, ListedColormap

    # pink for counts below the minimum, a green gradient from the minimum up to the largest count
    greens = [colormaps["Greens"](0.35 + 0.45 * t) for t in np.linspace(0, 1, top - minimum + 1)] if top > minimum else [colormaps["Greens"](0.35)]
    cmap = ListedColormap([BELOW] * minimum + greens)
    norm = BoundaryNorm(np.arange(0, minimum + len(greens) + 1), cmap.N)
    bar = fig.colorbar(ScalarMappable(norm, cmap), ax=ax, fraction=0.046, pad=0.04)
    ticks = [0.5, minimum + 0.5] if top <= minimum else [0.5, minimum + 0.5, top + 0.5]
    labels = ["0", f"{minimum} (min)"] if top <= minimum else ["0", f"{minimum} (min)", f"{top} (max)"]
    bar.set_ticks(ticks)
    bar.set_ticklabels(labels)
    bar.set_label(f"episodes per cell (pink = below {minimum}, green = met)")


def _counts_panel(fig, ax, cells: list[tuple[Rect, int]], minimum: int, inside: Rect, labels, title: str, annotate: bool) -> None:
    top = max([n for _, n in cells] + [minimum])
    rects = [r for r, _ in cells]
    _draw(ax, rects, [_count_color(n, minimum, top) for _, n in cells], [str(n) for _, n in cells] if annotate else None, inside, labels)
    met = sum(n >= minimum for _, n in cells)
    ax.set_title(f"{title}\n{met}/{len(cells)} cells have at least {minimum} episodes", fontsize=10)
    _count_colorbar(fig, ax, minimum, top)


def _runs_panel(fig, ax, cells: list[tuple[Rect, int, int]], inside: Rect, labels, title: str, annotate: bool) -> None:
    rects = [r for r, _, _ in cells]
    _draw(ax, rects, [_rate_color(n, s) for _, n, s in cells], [f"{s}/{n}" if n else "" for _, n, s in cells] if annotate else None, inside, labels)
    ax.set_title(title, fontsize=10)
    _rate_colorbar(fig, ax)


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    _pyplot().close(fig)
    return path


def _grid_rects(x_range, y_range, counts) -> list[tuple[Rect, int]]:
    nh, nw = len(counts), len(counts[0])
    dx, dy = (x_range[1] - x_range[0]) / nw, (y_range[1] - y_range[0]) / nh
    return [((x_range[0] + i * dx, x_range[0] + (i + 1) * dx, y_range[0] + j * dy, y_range[0] + (j + 1) * dy), counts[j][i]) for j in range(nh) for i in range(nw)]


def _dataset_figure(cells, minimum, inside, labels, title, annotate, path: Path) -> Path:
    fig, ax = _pyplot().subplots(figsize=(7, 5.5))
    _counts_panel(fig, ax, cells, minimum, inside, labels, title, annotate)
    return _save(fig, path)


def _comparison_figure(count_cells, run_cells, minimum, inside, labels, title, annotate, path: Path) -> Path:
    fig, (left, right) = _pyplot().subplots(1, 2, figsize=(14, 5.5))
    _counts_panel(fig, left, count_cells, minimum, inside, labels, f"{title}: dataset episodes per cell", annotate)
    _runs_panel(fig, right, run_cells, inside, labels, f"{title}: rollout runs per cell (colour = success rate)", annotate)
    return _save(fig, path)


def figure_dir(store_root: Path) -> Path:
    return store_root / "figures"


def compare_figure_dir(store_root: Path) -> Path:
    return figure_dir(store_root) / "compare"


def _clear(directory: Path) -> None:
    if directory.is_dir():
        for old in directory.glob("*.png"):
            old.unlink()


def save_figures(store_root: Path, result, checks: bool = True, comparisons: bool = True, label: str = "") -> list[Path]:
    """Write the figures of a ``VerifyResult``, replacing the earlier ones of the same kind; returns their paths.

    Dataset checks go to ``<store_root>/figures/``, rollout comparisons to ``<store_root>/figures/compare/``;
    ``checks=False`` (``compare``) leaves the first kind alone, ``comparisons=False`` (``verify``) the second.
    """
    out, compare_out = figure_dir(store_root), compare_figure_dir(store_root)
    prefix = f"{label} · " if label else ""
    if checks:
        _clear(out)
    if comparisons:
        _clear(compare_out)
    paths: list[Path] = []
    for check in result.checks if checks else []:
        for axis in check.axes:
            if isinstance(axis, ObjectPositionCheck):
                for t in axis.coverage:
                    cells = _grid_rects(t.x_range, t.y_range, t.counts)
                    annotate = len(t.counts) <= ANNOTATE_MAX and len(t.counts[0]) <= ANNOTATE_MAX
                    inside = (*t.x_range, *t.y_range)
                    paths.append(_dataset_figure(
                        cells, t.min_episodes_per_cell, inside, ("x (m)", "y (m)"),
                        f"{prefix}{t.object_name} starts", annotate,
                        out / f"{check.spec}__{t.object_name}.png",
                    ))
            elif isinstance(axis, LightingCheck):
                for t in axis.coverage:
                    r = t.req
                    cells = _grid_rects((float(r.i0), float(r.i1)), (float(r.t0), float(r.t1)), t.counts)
                    annotate = len(t.counts) <= ANNOTATE_MAX and len(t.counts[0]) <= ANNOTATE_MAX
                    paths.append(_dataset_figure(
                        cells, r.min_episodes, (float(r.i0), float(r.i1), float(r.t0), float(r.t1)), ("intensity", "color temperature (K)"),
                        f"{prefix}{t.light} at the start of each episode", annotate,
                        out / f"{check.spec}__{t.light}.png",
                    ))
    for comparison in result.comparisons if comparisons else []:
        for axis in comparison.axes:
            stem = f"{comparison.spec}__{comparison.rollout}"
            if isinstance(axis, ObjectPositionComparison):
                for o in axis.objects:
                    rows = [c for row in o.cells for c in row] + list(o.outside)
                    rect = lambda c: (*c.x_range, *c.y_range)  # noqa: E731
                    annotate = len(o.cells) <= ANNOTATE_MAX and len(o.cells[0]) <= ANNOTATE_MAX and not o.outside
                    x0, x1, y0, y1 = o.requirement_area
                    paths.append(_comparison_figure(
                        [(rect(c), c.episodes) for c in rows], [(rect(c), c.runs, c.successes) for c in rows],
                        o.min_episodes, (x0, x1, y0, y1), ("x (m)", "y (m)"), prefix + o.object_name, annotate,
                        compare_out / f"{stem}__{o.object_name}.png",
                    ))
            elif isinstance(axis, LightingComparison):
                for light in axis.lights:
                    r = light.req
                    cells = {(i, j): light.cells.get((i, j)) for j in range(r.nt) for i in range(r.ni)}
                    cells.update({key: c for key, c in light.cells.items() if not c.inside})
                    rows = []
                    for (i, j), c in cells.items():
                        episodes = light.counts[j * r.ni + i] if r.inside(i, j) else 0
                        rows.append((r.bounds(i, j), episodes, c.runs if c else 0, c.successes if c else 0))
                    annotate = r.ni <= ANNOTATE_MAX and r.nt <= ANNOTATE_MAX and all(c.inside for c in light.cells.values())
                    paths.append(_comparison_figure(
                        [(rect, e) for rect, e, _, _ in rows], [(rect, n, s) for rect, _, n, s in rows],
                        r.min_episodes, (float(r.i0), float(r.i1), float(r.t0), float(r.t1)), ("intensity", "color temperature (K)"), prefix + light.light, annotate,
                        compare_out / f"{stem}__{light.light}.png",
                    ))
    return paths
