"""Lethal-potentially lethal (LPL) model (Curtis 1986, doi:10.2307/3576798).

Irreparable lethal lesions plus potentially lethal lesions that are repaired,
misrepaired pairwise, or fixed when the repair time runs out. One of the two
kinetic ancestors of [`pyradbio.models.rmf`][]; the other is
[`pyradbio.models.rmr`][]. No radiation-quality input, so not a
``BiophysicalModel``.

Curtis 1986 has an erratum (Radiat. Res. 119:584, 1989, doi:10.2307/3577534)
that re-typesets some equations without changing them; the model follows its
forms. No parameter set from the paper ships yet; see
``docs/references/LPL_Curtis1986.md``.
"""

from pyradbio.models.lpl.model import LPLLesions, LPLModel

__all__ = ["LPLLesions", "LPLModel"]
