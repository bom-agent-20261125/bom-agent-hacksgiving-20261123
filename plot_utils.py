"""Unified plotting helper.

``save()`` is the only sanctioned way to write a figure: fixed dpi (from
config), lowercase-underscore file names, and always png + pdf.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")  # headless-safe, must be set before pyplot import
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from config import CFG, path


def save(fig: Figure, name: str, formats: Sequence[str] | None = None) -> list[Path]:
    """Save a figure to figures/ in png and pdf at the configured dpi.

    Args:
        fig: Matplotlib figure to persist.
        name: File stem. Must be lowercase with underscores.
        formats: Optional override of ``CFG.plot.formats``.

    Returns:
        List of written file paths, one per format.

    Raises:
        ValueError: If ``name`` contains uppercase letters or spaces.
    """
    if name != name.lower() or " " in name:
        raise ValueError(f"figure name must be lowercase_with_underscores: {name!r}")

    formats = list(formats) if formats is not None else list(CFG.plot.formats)
    out_dir = path("figures_dir")
    # Matplotlib stamps the current time into PDF /CreationDate by default;
    # a configured fixed value keeps regenerated figures byte-reproducible.
    stamp = getattr(CFG.plot, "pdf_creation_date", None)
    pdf_metadata = None
    if stamp:
        pdf_metadata = {
            "CreationDate": datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
        }
    written: list[Path] = []
    for fmt in formats:
        target = out_dir / f"{name}.{fmt}"
        kwargs = dict(dpi=CFG.plot.dpi, bbox_inches="tight", facecolor="white")
        if fmt == "pdf" and pdf_metadata is not None:
            kwargs["metadata"] = pdf_metadata
        fig.savefig(target, **kwargs)
        written.append(target)
    plt.close(fig)
    return written


def new_fig(figsize: Sequence[float] | None = None) -> tuple[Figure, object]:
    """Create a figure with exactly one axes at the configured size.

    Args:
        figsize: Optional (width, height) in inches, overrides config.

    Returns:
        Tuple ``(figure, axes)``.  Callers must draw on the returned axes;
        never call ``add_subplot`` again, which would stack a second axes
        on top and corrupt ticks / colorbar layout.
    """
    size = tuple(figsize) if figsize is not None else tuple(CFG.plot.figsize)
    fig, ax = plt.subplots(figsize=size)
    return fig, ax


__all__ = ["save", "new_fig"]
