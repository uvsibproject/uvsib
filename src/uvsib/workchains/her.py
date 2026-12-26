"""
HER (Hydrogen Evolution Reaction) overpotential calculator.

Uses the computational hydrogen electrode (CHE) model. The single
intermediate is *H; the Sabatier volcano apex is |ΔG_H*| ≈ 0.

Supported pathways
------------------
volmer            : * + H+ + e- → *H,  then *H + H+ + e- → H2(g) + *
volmer_heyrovsky  : the same mechanism under its older name
volmer_tafel      : * + H+ + e- → *H,  then 2 *H → H2(g) + 2 *

'volmer' is the name the web frontend submits: the Volmer-Heyrovsky mechanism,
2 H+ + 2 e- → H2. Its limiting potential gives eta = |ΔG_H*|.

Tafel is a different elementary reaction from Heyrovsky: it is chemical (no
electron, so it does not shift with the potential), needs two *H and has
ΔG = -2 ΔG_H* (without *H-*H interaction, which is not computed), against
-ΔG_H* + e U for Heyrovsky. The two agree only per *H and at U = 0 V.
'volmer_tafel' is kept so that existing results and submissions stay valid. It
is evaluated with the Volmer-Heyrovsky steps, so its eta = |ΔG_H*| is the
activity descriptor, NOT a limiting potential of the Tafel route.
"""

from uvsib.workchains.utils import load_zpe, che_overpotential

_ZPE = load_zpe("her")

# Pathway definitions. See co2rr.py for convention notes: each dict is ONE
# elementary reaction (products +, reactants -); a consumed (H+ + e-) -> 'H2':
# -1/2, a released H2 molecule -> +1. Steps are summed individually, never
# differenced (utils.che_overpotential). U_eq = 0 (HER is defined at RHE), so
# the overpotential reduces to |ΔG_H*|. The Heyrovsky step releases one H2
# (+1) and consumes one (H+ + e-) (-1/2), net 'H2': +1/2.
# 'volmer_tafel' uses the same steps (see the module docstring). A strict Tafel
# step (2 *H, 'e-': 0) would leave Volmer as the only step that sets eta, so
# eta = ΔG_H* would turn negative for strong binders and rank them best.
HER_PATHWAYS = {
    "volmer": {
        "equilibrium_potential": 0.00,   # V vs RHE (HER reference)
        "n_electrons": 2,
        "steps": [
            {},
            {'*H': +1, '*':  -1, 'H2': -1/2, 'e-': 1, 'H+': 1},   # Volmer: * + (H+ + e-) → *H
            {'*':  +1, '*H': -1, 'H2': +1/2, 'e-': 1, 'H+': 1},   # Heyrovsky: *H + (H+ + e-) → H2(g) + * (+1 gas - 1/2 e-)
        ],
    },
    "volmer_tafel": {
        "equilibrium_potential": 0.00,   # V vs RHE (HER reference)
        "n_electrons": 2,
        "steps": [
            {},
            {'*H': +1, '*':  -1, 'H2': -1/2, 'e-': 1, 'H+': 1},   # Volmer: * + (H+ + e-) → *H
            {'*':  +1, '*H': -1, 'H2': +1/2, 'e-': 1, 'H+': 1},   # evaluated as Heyrovsky: |ΔG_H*| descriptor, not a Tafel step
        ],
    },
    "volmer_heyrovsky": {
        "equilibrium_potential": 0.00,
        "n_electrons": 2,
        "steps": [
            {},
            {'*H': +1, '*':  -1, 'H2': -1/2, 'e-': 1, 'H+': 1},   # Volmer: * + (H+ + e-) → *H
            {'*':  +1, '*H': -1, 'H2': +1/2, 'e-': 1, 'H+': 1},   # Heyrovsky: *H + (H+ + e-) → H2(g) + * (+1 gas - 1/2 e-)
        ],
    },
}


def calculate_her_overpotential(adsorption_energies, pathway_name):
    """Calculate HER overpotential using the CHE model.

    Parameters
    ----------
    adsorption_energies : dict
        DFT or ML energies of surface intermediates. Required key: '*H'.
    pathway_name : str
        One of: 'volmer', 'volmer_tafel', 'volmer_heyrovsky'.

    Returns
    -------
    overpotential : float
        |ΔG_H*| in V: the thermodynamic overpotential of Volmer-Heyrovsky,
        the activity descriptor for 'volmer_tafel'.
    dg_steps : list[float]
        ΔG per elementary step at U = 0 V vs RHE (eV).
    dg_cumulative : list[float]
        Cumulative free energies [0, ΔG1, ΔG1+ΔG2, ...] at U = 0 V (eV).

    Raises
    ------
    ValueError
        If pathway_name is not supported.
    KeyError
        If a required adsorbate or gas-phase reference key is missing from
        adsorption_energies (e.g. '*H' or 'H2').
    """
    if pathway_name not in HER_PATHWAYS:
        raise ValueError(
            f"Unsupported HER pathway: '{pathway_name}'. "
            f"Supported: {list(HER_PATHWAYS.keys())}"
        )

    # Gas-phase references (H2, ...) are computed per-molecule from
    # molecular_references/*.vasp and arrive inside adsorption_energies
    # alongside the surface intermediates and the clean slab. ZPE is added
    # inside che_overpotential, so the stored energies are raw electronic.
    pathway = HER_PATHWAYS[pathway_name]
    return che_overpotential(
        pathway["steps"], adsorption_energies, _ZPE,
        pathway["equilibrium_potential"], reduction=True,
        n_electrons=pathway["n_electrons"],   # checked against the steps
    )
