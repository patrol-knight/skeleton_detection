"""Shared matplotlib style for the documentation figures (Arial-compatible, 10 pt)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

_available = {f.name for f in font_manager.fontManager.ttflist}
_family = next((n for n in ("Arial", "Liberation Sans") if n in _available), "DejaVu Sans")
plt.rcParams.update({"font.family": _family, "font.size": 10, "axes.titlesize": 10,
                     "axes.labelsize": 10, "legend.fontsize": 10, "xtick.labelsize": 10, "ytick.labelsize": 10,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 150})

BASE, CLUST, REF, INPUT = "#2a6fb0", "#d0632a", "#4a4a4a", "#9a9a9a"
