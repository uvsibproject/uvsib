"""
CER (Chlorine Evolution Reaction) overpotential calculator.

Uses the CHE-equivalent framework with the Cl-/Cl2 couple as reference
(E° ≈ 1.36 V vs SHE at 25 °C, unit chloride activity and standard Cl2
pressure). Each electrochemical step transfers
(Cl- + e-), bookkept via Cl2: +1/2 in analogy to H2: +1/2 in OER/CO2RR.

Supported pathways
------------------
volmer           : * + Cl- → *Cl + e-,   then *Cl + Cl- → Cl2(g) + * + e-
volmer_heyrovsky : the same mechanism under its older name
volmer_tafel     : * + Cl- → *Cl + e-,   then 2 *Cl → Cl2(g) + 2 *
krishtalik       : *O + Cl- → *OCl + e-, then *OCl + Cl- → Cl2(g) + *O + e-
                   (O-covered oxide route on RuO2(110), IrO2(110), Co3O4)

'krishtalik' is a legacy identifier, kept for stored results and submissions.
The mechanism is Volmer-Heyrovsky-type via *OCl (one electron per step), NOT
the classical Volmer-Krishtalik mechanism, which oxidises adsorbed Cl to a
positively charged intermediate before a chemical step releases Cl2.

'volmer' is the name the web frontend submits: the Volmer-Heyrovsky mechanism,
2 Cl- → Cl2 + 2 e-. Its limiting potential gives eta = |ΔG_Cl*|.

Tafel is a different elementary reaction from Heyrovsky: it is chemical (no
electron, so it does not shift with the potential), needs two *Cl and has
ΔG = -2 ΔG_Cl* (without *Cl-*Cl interaction, which is not computed), against
-ΔG_Cl* - e U for Heyrovsky (U vs the Cl-/Cl2 couple). The two agree only per
*Cl and at U = 0 V. 'volmer_tafel' is kept so that existing results and
submissions stay valid. It is evaluated with the Volmer-Heyrovsky steps, so its
eta = |ΔG_Cl*| is the activity descriptor, NOT a limiting potential of the
Tafel route.

CER electrochemical steps consume Cl- (not H+); the Cl2 gas-phase reference
must be present in adsorption_energies (computed per-molecule from
molecular_references/cl2.vasp) for the calculation to succeed.
"""

from uvsib.workchains.utils import load_zpe, che_overpotential

_ZPE = load_zpe("cer")

# Chlorine evolution is an OXIDATION referenced to the Cl-/Cl2 couple. Each
# dict is ONE elementary reaction (products +, reactants -). One consumed
# (Cl- - e-) is referenced to 1/2 Cl2 just as (H+ + e-) is to 1/2 H2 in OER,
# so a step that consumes Cl- carries 'Cl2': -1/2 and one that releases a Cl2
# molecule carries +1/2 (net of the consumed Cl-). Steps are summed
# individually, never differenced (utils.che_overpotential).
# Electron / proton counts: every step is one electron and no proton
# ('e-': 1, 'H+': 0). 'volmer_tafel' uses the Volmer-Heyrovsky steps (see the
# module docstring); a strict chemical Tafel step would make eta negative for
# strong binders, as explained in her.py.
#
# Overpotential is taken vs the Cl-/Cl2 reference itself, where the equilibrium
# offset is 0 (the 1.36 V below is only the Cl-/Cl2 potential vs SHE, used for
# reporting -- it is NOT subtracted in the limiting-potential overpotential,
# exactly as OER subtracts 1.23 V because RHE != the O2/H2O couple but CER's
# reference IS its own couple).
CER_U_SHE = 1.36  # V vs SHE, Cl-/Cl2 couple (documentation only)
CER_PATHWAYS = {
    "volmer": {
        "equilibrium_potential": 1.36,    # V vs SHE (Cl-/Cl2 couple)
        "n_electrons": 2,
        "steps": [
            {},
            {'*Cl': +1, '*':   -1, 'Cl2': -1/2, 'e-': 1, 'H+': 0},          # Volmer: * + Cl- → *Cl (+ e-)
            {'*':   +1, '*Cl': -1, 'Cl2': +1/2, 'e-': 1, 'H+': 0},          # Heyrovsky: *Cl + Cl- → Cl2(g) + * (+ e-)
        ],
    },
    "volmer_tafel": {
        "equilibrium_potential": 1.36,    # V vs SHE (Cl-/Cl2 couple)
        "n_electrons": 2,
        "steps": [
            {},
            {'*Cl': +1, '*':   -1, 'Cl2': -1/2, 'e-': 1, 'H+': 0},          # Volmer: * + Cl- → *Cl (+ e-)
            {'*':   +1, '*Cl': -1, 'Cl2': +1/2, 'e-': 1, 'H+': 0},          # evaluated as Heyrovsky: |dG_Cl*| descriptor, not a Tafel step
        ],
    },
    "volmer_heyrovsky": {
        "equilibrium_potential": 1.36,
        "n_electrons": 2,
        "steps": [
            {},
            {'*Cl': +1, '*':   -1, 'Cl2': -1/2, 'e-': 1, 'H+': 0},          # Volmer: * + Cl- → *Cl (+ e-)
            {'*':   +1, '*Cl': -1, 'Cl2': +1/2, 'e-': 1, 'H+': 0},          # Heyrovsky: *Cl + Cl- → Cl2(g) + * (+ e-)
        ],
    },
    "krishtalik": {
        "equilibrium_potential": 1.36,
        "n_electrons": 2,
        "steps": [
            {},
            {'*OCl': +1, '*O':   -1, 'Cl2': -1/2, 'e-': 1, 'H+': 0},        # *O + Cl- → *OCl (+ e-)
            {'*O':   +1, '*OCl': -1, 'Cl2': +1/2, 'e-': 1, 'H+': 0},        # *OCl + Cl- → Cl2(g) + *O (+ e-)
        ],
    },
}


def calculate_cer_overpotential(adsorption_energies, pathway_name):
    """Calculate CER overpotential using the CHE-equivalent model.

    Parameters
    ----------
    adsorption_energies : dict
        DFT or ML energies of surface intermediates. Required keys depend
        on the pathway: '*Cl' for 'volmer' / 'volmer_tafel' / 'volmer_heyrovsky';
        '*OCl' and '*O' for 'krishtalik'.
    pathway_name : str
        One of: 'volmer', 'volmer_tafel', 'volmer_heyrovsky', 'krishtalik'.

    Returns
    -------
    overpotential : float
        Thermodynamic overpotential in V (positive = more difficult); for
        'volmer_tafel' the activity descriptor |ΔG_Cl*|.
    dg_steps : list[float]
        ΔG per elementary step at U = 0 V vs the Cl-/Cl2 reference (eV).
    dg_cumulative : list[float]
        Cumulative free energies [0, ΔG1, ΔG1+ΔG2, ...] at U = 0 V (eV).

    Raises
    ------
    ValueError
        If pathway_name is not supported.
    KeyError
        If a required adsorbate or gas-phase reference key is missing from
        adsorption_energies (e.g. '*Cl', '*OCl', '*O', or 'Cl2').
    """
    if pathway_name not in CER_PATHWAYS:
        raise ValueError(
            f"Unsupported CER pathway: '{pathway_name}'. "
            f"Supported: {list(CER_PATHWAYS.keys())}"
        )

    # Gas-phase references (Cl2, ...) are computed per-molecule from
    # molecular_references/*.vasp and arrive inside adsorption_energies
    # alongside the surface intermediates and the clean slab. ZPE is added
    # inside che_overpotential, so the stored energies are raw electronic.
    # Oxidation, referenced to the Cl-/Cl2 couple -> equilibrium offset 0
    # (CER_U_SHE = 1.36 V is the SHE conversion, used only for reporting).
    pathway = CER_PATHWAYS[pathway_name]
    return che_overpotential(
        pathway["steps"], adsorption_energies, _ZPE,
        equilibrium_potential=0.0, reduction=False,
        n_electrons=pathway["n_electrons"],   # checked against the steps
    )
