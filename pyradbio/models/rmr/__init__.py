"""Repair-misrepair (RMR) model (Tobias 1985, doi:10.2307/3583515).

Uncommitted lesions are removed by linear self-repair (correct with probability
``phi``) and by pairwise quadratic repair, which is lethal misrepair. One of the
two kinetic ancestors of [`pyradbio.models.rmf`][]; the other is
[`pyradbio.models.lpl`][]. No radiation-quality input, so not a
``BiophysicalModel``; see ``docs/references/RMR_Tobias1985.md``.
"""

from pyradbio.models.rmr.model import RMRModel

__all__ = ["RMRModel"]
