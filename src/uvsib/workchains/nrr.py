"""
NRR (Nitrogen Reduction Reaction) overpotential calculator.

Electrochemical analog of Haber-Bosch. Strongly limited by HER
competition and by weak *N2 binding on most metals.

Supported pathways
------------------
distal       : *N2 → *NNH → *NNH2 → *N + NH3 → *NH → *NH2 → *NH3 → NH3
               (distal N hydrogenated and released first)
alternating  : *N2 → *NNH → *NHNH → *NHNH2 → *N2H4 → *NH2 + NH3 → *NH3 → NH3
               (H atoms alternate between the two N atoms)
dissociative : N2 → 2 *N → 2 *NH → 2 *NH2 → 2 *NH3 → 2 NH3
               (single-site bookkeeping; favoured by strong *N binding, but
               too strong binding can poison the surface). The steps below
               complete and release one NH3 before the second N is
               hydrogenated; in Skulason et al. (2012, eqs 13-21) both N go
               to *NH, then *NH2, then *NH3 before desorption. With
               independent-site energies both orders give the same eta.

NH3 release
-----------
Every pathway forms *NH3 first and releases it in a chemical step, like the
NO / NO3- -> NH3 pathways, so eta does not depend on how the release is
written. The first NH3 of 'distal' and 'alternating' leaves in the step that
breaks the N-N bond (written as one net step, which does not mean that both
happen at the same time). *NH3 that is less stable
than released NH3, or that desorbs during relaxation, is counted as released
(gas limit, utils.che_overpotential). An uphill desorption is not part of eta;
it is reported as a chemical step.

Not in eta: the N2 scission of 'dissociative' (a chemical step: a low or even
negative eta does not mean an active surface) and the competition with HER.
NH4+ is not modelled; it is the main dissolved form below about pH 9.25.
"""

from uvsib.workchains.utils import load_zpe, che_overpotential

_ZPE = load_zpe("nrr")

# Pathway definitions. See co2rr.py for convention notes: each dict is ONE
# elementary reaction (products +, reactants -); consumed (H+ + e-) -> 'H2':
# -1/2, released NH3 -> +1, consumed N2 -> -1. Steps are summed individually,
# never differenced (utils.che_overpotential).
# Every step also states its electron and proton counts, 'e-': n_e and
# 'H+': n_H (no energy; n_e == 0 marks a chemical step). Only steps with
# n_e > 0 set the limiting potential, each as dG / n_e; chemical steps are
# reported next to eta (utils.che_step_analysis).
# 'dissociative' hydrogenates BOTH *N from the N2 scission, one after the
# other, so the cycle closes: N2 + 6 (H+ + e-) -> 2 NH3. Single-site
# bookkeeping: the second *N has the same step energies as the first (no N-N
# interaction on the slab).
#
# Product reference: NH3(aq), N2(g) + 6 (H+ + e-) -> 2 NH3(aq), U_eq = 0.092 V
# (NH3(g) would be 0.057 V). The steps are closed on the experimental total
# -6 * 0.092 = -0.552 eV, the residual split equally over the two NH3 releases
# (utils.che_overpotential, pin_species='NH3'), so both released NH3 carry the
# same aqueous reference. The NH3 molecule is still computed, but its energy
# cancels out. No explicit entropy or solvation term is added: the residual
# takes up both, together with the model error of the N2 -> 2 NH3 energy.
NRR_PATHWAYS = {
    "distal": {
        "equilibrium_potential": 0.092,   # V vs RHE (N2(g)/NH3(aq), standard dGf)
        "n_electrons": 6,
        "gas_limit": ["*NH3"],            # *NH3 above released NH3 leaves (utils.che_overpotential)
        "steps": [
            {},
            {'*N2':     +1, '*':       -1, 'N2': -1, 'e-': 0, 'H+': 0},      # N2 + * → *N2 (chemical adsorption)
            {'*NNH':    +1, '*N2':     -1, 'H2': -1/2, 'e-': 1, 'H+': 1},    # *N2 + (H+ + e-) → *NNH
            {'*NNH2':   +1, '*NNH':    -1, 'H2': -1/2, 'e-': 1, 'H+': 1},    # *NNH + (H+ + e-) → *NNH2
            {'*N':      +1, 'NH3': +1, '*NNH2': -1, 'H2': -1/2, 'e-': 1, 'H+': 1}, # *NNH2 + (H+ + e-) → *N + NH3(aq) (net step: N-N cleavage and release)
            {'*NH':     +1, '*N':      -1, 'H2': -1/2, 'e-': 1, 'H+': 1},    # *N + (H+ + e-) → *NH
            {'*NH2':    +1, '*NH':     -1, 'H2': -1/2, 'e-': 1, 'H+': 1},    # *NH + (H+ + e-) → *NH2
            {'*NH3':    +1, '*NH2':     -1, 'H2': -1/2, 'e-': 1, 'H+': 1},   # *NH2 + (H+ + e-) → *NH3
            {'*':       +1, 'NH3': +1, '*NH3': -1, 'e-': 0, 'H+': 0},        # *NH3 → NH3(aq) + * (chemical desorption)
        ],
    },
    "alternating": {
        "equilibrium_potential": 0.092,
        "n_electrons": 6,
        "gas_limit": ["*NH3"],            # *NH3 above released NH3 leaves (utils.che_overpotential)
        "steps": [
            {},
            {'*N2':     +1, '*':        -1, 'N2': -1, 'e-': 0, 'H+': 0},     # N2 + * → *N2
            {'*NNH':    +1, '*N2':      -1, 'H2': -1/2, 'e-': 1, 'H+': 1},   # *N2 + (H+ + e-) → *NNH
            {'*NHNH':   +1, '*NNH':     -1, 'H2': -1/2, 'e-': 1, 'H+': 1},   # *NNH + (H+ + e-) → *NHNH (H to near N)
            {'*NHNH2':  +1, '*NHNH':    -1, 'H2': -1/2, 'e-': 1, 'H+': 1},   # *NHNH + (H+ + e-) → *NHNH2
            {'*N2H4':   +1, '*NHNH2':   -1, 'H2': -1/2, 'e-': 1, 'H+': 1},   # *NHNH2 + (H+ + e-) → *N2H4 (hydrazine)
            {'*NH2':    +1, 'NH3': +1, '*N2H4': -1, 'H2': -1/2, 'e-': 1, 'H+': 1}, # *N2H4 + (H+ + e-) → *NH2 + NH3(aq) (net step: N-N cleavage and release)
            {'*NH3':    +1, '*NH2':     -1, 'H2': -1/2, 'e-': 1, 'H+': 1},   # *NH2 + (H+ + e-) → *NH3
            {'*':       +1, 'NH3': +1, '*NH3': -1, 'e-': 0, 'H+': 0},        # *NH3 → NH3(aq) + * (chemical desorption)
        ],
    },
    "dissociative": {
        "equilibrium_potential": 0.092,
        "n_electrons": 6,
        "gas_limit": ["*NH3"],            # *NH3 above released NH3 leaves (utils.che_overpotential)
        "steps": [
            {},
            {'*N':   +2, '*':    -2, 'N2': -1, 'e-': 0, 'H+': 0},            # N2 + 2* → 2 *N (chemical scission)
            {'*NH':  +1, '*N':   -1, 'H2': -1/2, 'e-': 1, 'H+': 1},          # first *N + (H+ + e-) → *NH
            {'*NH2': +1, '*NH':  -1, 'H2': -1/2, 'e-': 1, 'H+': 1},          # *NH + (H+ + e-) → *NH2
            {'*NH3': +1, '*NH2': -1, 'H2': -1/2, 'e-': 1, 'H+': 1},          # *NH2 + (H+ + e-) → *NH3
            {'*':    +1, 'NH3': +1, '*NH3': -1, 'e-': 0, 'H+': 0},           # *NH3 → NH3(aq) + * (chemical desorption)
            {'*NH':  +1, '*N':   -1, 'H2': -1/2, 'e-': 1, 'H+': 1},          # second *N + (H+ + e-) → *NH
            {'*NH2': +1, '*NH':  -1, 'H2': -1/2, 'e-': 1, 'H+': 1},          # *NH + (H+ + e-) → *NH2
            {'*NH3': +1, '*NH2': -1, 'H2': -1/2, 'e-': 1, 'H+': 1},          # *NH2 + (H+ + e-) → *NH3
            {'*':    +1, 'NH3': +1, '*NH3': -1, 'e-': 0, 'H+': 0},           # *NH3 → NH3(aq) + * (chemical desorption)
        ],
    },
}


def calculate_nrr_overpotential(adsorption_energies, pathway_name):
    """Calculate NRR overpotential using the CHE model.

    Parameters
    ----------
    adsorption_energies : dict
        DFT or ML energies of surface intermediates. Required keys depend
        on the pathway: '*N2', '*NNH', '*NNH2', '*N', '*NH', '*NH2'
        for 'distal'; '*N2', '*NNH', '*NHNH', '*NHNH2', '*N2H4', '*NH2' for
        'alternating'; '*N', '*NH', '*NH2' for 'dissociative'. '*NH3' in all
        three; if it is missing (desorbed), it counts as released NH3.
    pathway_name : str
        One of: 'distal', 'alternating', 'dissociative'.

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
        adsorption_energies (e.g. '*N2', '*N', 'N2', 'NH3').
    """
    if pathway_name not in NRR_PATHWAYS:
        raise ValueError(
            f"Unsupported NRR pathway: '{pathway_name}'. "
            f"Supported: {list(NRR_PATHWAYS.keys())}"
        )

    # Gas-phase references (N2, NH3, H2, H2O) are computed per-molecule from
    # molecular_references/*.vasp and arrive inside adsorption_energies
    # alongside the surface intermediates and the clean slab. ZPE is added
    # inside che_overpotential, so the stored energies are raw electronic.
    pathway = NRR_PATHWAYS[pathway_name]
    return che_overpotential(
        pathway["steps"], adsorption_energies, _ZPE,
        pathway["equilibrium_potential"], reduction=True,
        n_electrons=pathway["n_electrons"], pin_total=True, pin_species="NH3",
        gas_limit=pathway.get("gas_limit"),
    )
