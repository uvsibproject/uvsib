"""
ORR (Oxygen Reduction Reaction) overpotential calculator.

Cathodic counterpart of OER. For conventional single-site associative 4e-
ORR, the approximate *OH-*OOH adsorption free-energy scaling relation
(~3.2 eV) implies an idealized minimum overpotential of ~0.37 V within the
CHE model. It does not directly apply to the dissociative pathway, which
bypasses *OOH, or to the 2e- H2O2 pathway. Catalysts with distinct binding
sites may also deviate from it. It is not a floor on calculated results.

Supported pathways
------------------
4e_associative   : O2 + 4(H+ + e-) → 2 H2O via *O2 → *OOH → *O → *OH
4e_dissociative  : O2 → 2 *O, then 2*O → 2 *OH → 2 H2O
2e_to_h2o2       : O2 + 2(H+ + e-) → H2O2 via *O2 → *OOH (no O-O cleavage)

Gas-phase references (O2, H2, H2O, and H2O2 for the 2e- route) arrive inside
adsorption_energies, computed per-molecule from molecular_references/*.vasp.

Gas limit (4e_associative, 2e_to_h2o2): O2 that binds less than the gas stays
in the gas (utils.che_overpotential): G_eff(*O2) = min(G(*O2), G(*) + G(O2)),
with O2 derived from H2O. O2(g) + (H+ + e-) -> *OOH is then one step, as in
Norskov 2004, and a site where *O2 desorbed counts at the gas level.
"""

from uvsib.workchains.utils import load_zpe, che_overpotential

_ZPE = load_zpe("orr")

# Experimental free energy of O2 + 2 H2 -> 2 H2O (4 x 1.23 V), sign reversed
G_ORR_TOTAL = 4.92  # eV

# Pathway definitions. See co2rr.py for convention notes: each dict is ONE
# elementary reaction (products +, reactants -); consumed (H+ + e-) -> 'H2':
# -1/2, released H2O / H2O2 -> +1, consumed O2 -> -1. Steps are summed
# individually, never differenced (utils.che_overpotential).
# Every step also states its electron and proton counts, 'e-': n_e and
# 'H+': n_H (no energy; n_e == 0 marks a chemical step). Only steps with
# n_e > 0 set the limiting potential, each as dG / n_e; chemical steps are
# reported next to eta (utils.che_step_analysis).
# '4e_dissociative' reduces BOTH *O from the O2 scission, one after the other,
# so the cycle closes: O2 + 4 (H+ + e-) -> 2 H2O, ending at -4.92 eV at 0 V like
# '4e_associative'. Single-site bookkeeping: the second *O has the same step
# energies as the first (no O-O interaction on the slab).
ORR_PATHWAYS = {
    "4e_associative": {
        "equilibrium_potential": 1.23,   # V vs RHE (O2/H2O 4e- equilibrium)
        "n_electrons": 4,
        "gas_limit": ["*O2"],            # *O2 above O2(g) stays in the gas (utils.che_overpotential)
        "steps": [
            {},
            {'*O2':     +1, '*':       -1, 'O2': -1, 'e-': 0, 'H+': 0},       # O2 + * → *O2 (chemical adsorption)
            {'*OOH':    +1, '*O2':     -1, 'H2': -1/2, 'e-': 1, 'H+': 1},     # *O2 + (H+ + e-) → *OOH
            {'*O':      +1, 'H2O': +1, '*OOH': -1, 'H2': -1/2, 'e-': 1, 'H+': 1}, # *OOH + (H+ + e-) → *O + H2O
            {'*OH':     +1, '*O':      -1, 'H2': -1/2, 'e-': 1, 'H+': 1},     # *O + (H+ + e-) → *OH
            {'*':       +1, 'H2O': +1, '*OH': -1, 'H2': -1/2, 'e-': 1, 'H+': 1}, # *OH + (H+ + e-) → H2O + *
        ],
    },
    "4e_dissociative": {
        "equilibrium_potential": 1.23,
        "n_electrons": 4,
        "steps": [
            {},
            {'*O':  +2, '*':   -2, 'O2': -1, 'e-': 0, 'H+': 0},               # O2 + 2* → 2 *O (2-site dissociation)
            {'*OH': +1, '*O':  -1, 'H2': -1/2, 'e-': 1, 'H+': 1},             # first *O + (H+ + e-) → *OH
            {'*':   +1, 'H2O': +1, '*OH': -1, 'H2': -1/2, 'e-': 1, 'H+': 1},  # *OH + (H+ + e-) → H2O + *
            {'*OH': +1, '*O':  -1, 'H2': -1/2, 'e-': 1, 'H+': 1},             # second *O + (H+ + e-) → *OH
            {'*':   +1, 'H2O': +1, '*OH': -1, 'H2': -1/2, 'e-': 1, 'H+': 1},  # *OH + (H+ + e-) → H2O + *
        ],
    },
    "2e_to_h2o2": {
        # Pinned: O2 + 2 (H+ + e-) -> H2O2(aq) = -2 x 0.70 eV closes the H2O2
        # release step. O2 is derived from H2O (below), so the only gas
        # reference left uncorrected is H2O2: the pin replaces the computed
        # gas-phase H2O2 by the experimental aqueous one, the usual choice for
        # the 2e- route (Siahrostami et al. 2013, Kulkarni et al. 2018). The
        # release step then depends on *OOH (and O2), not on E(H2O2).
        "equilibrium_potential": 0.70,   # V vs RHE (O2/H2O2(aq) 2e- equilibrium)
        "n_electrons": 2,
        "pin_total": True,
        "gas_limit": ["*O2"],
        "steps": [
            {},
            {'*O2':     +1, '*':       -1, 'O2': -1, 'e-': 0, 'H+': 0},       # O2 + * → *O2
            {'*OOH':    +1, '*O2':     -1, 'H2': -1/2, 'e-': 1, 'H+': 1},     # *O2 + (H+ + e-) → *OOH
            {'*':       +1, 'H2O2': +1, '*OOH': -1, 'H2': -1/2, 'e-': 1, 'H+': 1}, # *OOH + (H+ + e-) → H2O2(aq) + * (closed by the pin)
        ],
    },
}


def calculate_orr_overpotential(adsorption_energies, pathway_name):
    """Calculate ORR overpotential using the CHE model.

    Parameters
    ----------
    adsorption_energies : dict
        DFT or ML energies of surface intermediates. Required keys depend
        on the pathway: '*O2', '*OOH', '*O', '*OH' for the 4e- routes;
        '*O2', '*OOH' only for the 2e- route.
    pathway_name : str
        One of: '4e_associative', '4e_dissociative', '2e_to_h2o2'.

    Returns
    -------
    overpotential : float
        Thermodynamic overpotential in V (positive = more difficult).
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
        adsorption_energies (the '2e_to_h2o2' route additionally needs 'H2O2').
    """
    if pathway_name not in ORR_PATHWAYS:
        raise ValueError(
            f"Unsupported ORR pathway: '{pathway_name}'. "
            f"Supported: {list(ORR_PATHWAYS.keys())}"
        )

    # Gas-phase references (O2, H2, H2O, H2O2) are computed per-molecule from
    # molecular_references/*.vasp and arrive inside adsorption_energies
    # alongside the surface intermediates and the clean slab. ZPE is added
    # inside che_overpotential, so the stored energies are raw electronic.
    pathway = ORR_PATHWAYS[pathway_name]
    energies = dict(adsorption_energies)
    if 'H2O' in energies:
        # O2 is poorly described by PBE-level models: derive it from
        # O2 + 2 H2 -> 2 H2O (-4.92 eV) instead of using its computed energy.
        # Every ORR route transfers protons, so the job computes H2O for all
        # three and O2 is derived for each; only an energy set without H2O
        # falls back to the computed O2.
        energies['O2'] = (2 * (energies['H2O'] + _ZPE['H2O'])
                          - 2 * (energies['H2'] + _ZPE['H2'])
                          + G_ORR_TOTAL - _ZPE['O2'])
    return che_overpotential(
        pathway["steps"], energies, _ZPE,
        pathway["equilibrium_potential"], reduction=True,
        n_electrons=pathway["n_electrons"],   # checked against the steps
        pin_total=pathway.get("pin_total", False),   # only 2e_to_h2o2 (H2O2 release)
        gas_limit=pathway.get("gas_limit"),
    )
