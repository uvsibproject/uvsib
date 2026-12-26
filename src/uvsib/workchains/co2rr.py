"""
CO2RR (CO2 Reduction Reaction) overpotential calculator.
Supported pathways
------------------
co2_to_co     : CO2 → *COOH → *CO → CO(g)  (2e-, needs '*CO' and the CO(g) reference 'CO')
co2_to_hcooh  : CO2 → *OCHO → HCOOH(aq)  (2e-)
co_to_ch4     : CO(g) → *CO → CH4  (6e-, needs '*CO' and 'CO')
co_to_ch3oh   : CO(g) → *CO → CH3OH(aq)  (4e-, needs '*CO' and 'CO')
co2_to_ch4    : CO2 → CH4  (8e-, CO2 → *CO of co2_to_co, then the *CO → CH4 tail of co_to_ch4)
co2_to_ch3oh  : CO2 → CH3OH(aq)  (6e-, CO2 → *CO of co2_to_co, then the *CO → CH3OH tail of co_to_ch3oh)
co_to_c2h4    : 2 CO(g) → 2 *CO → C2H4  (8e-, C-C coupling via *OCCO, needs '*CO' and 'CO')

HCOOH(aq) as the product
------------------------
co2_to_hcooh is CO2(g) + 2 (H+ + e-) → HCOOH(aq), U_eq = -0.12 V vs RHE. The
pin closes the release step on the experimental total +0.24 eV, so
dG2 = 0.24 - dG1 and eta = |dG1 - 0.12|. The isolated HCOOH molecule is still
computed, but its energy cancels out; no explicit entropy or solvation term is
added. Acid-base speciation is not modelled: HCOOH(aq) <=> H+ + HCOO-(aq),
pKa about 3.75 at 298.15 K, so at neutral and alkaline pH the predominant
dissolved product is formate, not HCOOH(aq).

CH3OH(aq) as the product
------------------------
Both methanol pathways refer to CH3OH(aq). The potentials are used as rounded
here, so the totals agree within rounding only: -6 * 0.03 = -0.18 eV directly,
+2 * 0.10 - 4 * 0.10 = -0.20 eV through CO (-0.187 eV unrounded, both ways). No
explicit entropy or solvation term is added. Both are closed on their first step
(pin_step 0: CO adsorption, CO2 activation), so all steps from *CO to CH3OH(aq)
are the same in the two pathways; the last one is computed with the isolated
CH3OH molecule. The closed step of co2_to_ch3oh differs from the first step of
co2_to_co (closed on the CO desorption), so eta of these two pathways should
not be compared directly.

CO as a gas
-----------
CO(g) is the product of co2_to_co and the reactant of the co_to_* routes, so
those pathways carry an explicit chemical CO desorption / adsorption step and
need the CO(g) reference ('CO', molecular_references/co.vasp). The
thermodynamic pin closes that chemical step: the gas-reference residual lands
there instead of in an electrochemical step, and E(*CO) enters eta through the
neighbouring electrochemical step. The closed step is reported (as a chemical
step) next to eta: a strongly uphill *CO -> CO(g) marks CO poisoning.

In co2_to_co, CO that binds less than the gas leaves (gas limit,
utils.che_overpotential): G_eff(*CO) = min(G(*CO), G(*) + G(CO, gas)), with
the gas level set by the pinned total. *COOH -> CO(g) + H2O is then one
electrochemical step, and a site where *CO desorbed during relaxation counts
at the gas level instead of being dropped. Not in the co_to_* routes: there
CO must bind to be reduced.
"""

from uvsib.workchains.utils import load_zpe, che_overpotential

_ZPE = load_zpe("co2rr")

# Pathway definitions: each step is a dict of {species: stoichiometric_coefficient}
# for that ONE elementary reaction. Products = positive, reactants = negative.
# CHE bookkeeping: one consumed (H+ + e-) -> 'H2': -1/2; a released gas product
# (H2O, CH4, ...) -> +1; a consumed gas reactant (CO2) -> -1. The leading empty
# {} marks the reference state and is ignored. Each step's free energy is summed
# on its own (see utils.che_overpotential) -- NOT differenced. n_electrons is
# NOT informational: it sets the thermodynamic pin (G_total = -n_e * U_eq), so
# it must equal the sum of the steps' 'e-' counts (checked) and match the U_eq
# couple.
# Every step also states its electron and proton counts, 'e-': n_e and
# 'H+': n_H (no energy; n_e == 0 marks a chemical step). Only steps with
# n_e > 0 set the limiting potential, each as dG / n_e; chemical steps are
# reported next to eta (utils.che_step_analysis).
CO2RR_PATHWAYS = {
    "co2_to_co": {
        "equilibrium_potential": -0.10,  # V vs RHE (CO2/CO, standard dGf: -0.104; Nitopi 2019, Table 2)
        "n_electrons": 2,
        "gas_limit": ["*CO"],            # *CO above CO(g) leaves (utils.che_overpotential)
        "steps": [
            {},
            {'*COOH': +1, '*':   -1, 'CO2': -1, 'H2': -1/2, 'e-': 1, 'H+': 1}, # CO2(g) + * + (H+ + e-) → *COOH
            {'*CO':   +1, 'H2O': +1, '*COOH': -1, 'H2': -1/2, 'e-': 1, 'H+': 1}, # *COOH + (H+ + e-) → *CO + H2O
            {'*':     +1, 'CO':  +1, '*CO': -1, 'e-': 0, 'H+': 0},  # *CO → CO(g) + * (chemical desorption, closed by the pin)
        ],
    },
    "co2_to_hcooh": {
        "equilibrium_potential": -0.12,  # V vs RHE (CO2(g)/HCOOH(aq))
        "n_electrons": 2,
        "steps": [
            {},
            {'*OCHO': +1, '*':     -1, 'CO2': -1, 'H2': -1/2, 'e-': 1, 'H+': 1}, # CO2(g) + * + (H+ + e-) → *OCHO
            {'*':     +1, 'HCOOH': +1, '*OCHO': -1, 'H2': -1/2, 'e-': 1, 'H+': 1}, # *OCHO + (H+ + e-) → HCOOH(aq) + * (closed by the pin)
        ],
    },
    "co_to_ch4": {
        "equilibrium_potential": 0.26,   # V vs RHE (CO/CH4)
        "n_electrons": 6,
        "pin_step": 0,                   # close the CO adsorption step (see module docstring)
        "steps": [
            {},
            {'*CO':   +1, '*':     -1, 'CO': -1, 'e-': 0, 'H+': 0},  # CO(g) + * → *CO (chemical adsorption, closed by the pin)
            {'*CHO':  +1, '*CO':   -1, 'H2': -1/2, 'e-': 1, 'H+': 1}, # *CO + (H+ + e-) → *CHO
            {'*CHOH': +1, '*CHO':  -1, 'H2': -1/2, 'e-': 1, 'H+': 1}, # *CHO + (H+ + e-) → *CHOH
            {'*CH':   +1, 'H2O':   +1, '*CHOH': -1, 'H2': -1/2, 'e-': 1, 'H+': 1}, # *CHOH + (H+ + e-) → *CH + H2O
            {'*CH2':  +1, '*CH':   -1, 'H2': -1/2, 'e-': 1, 'H+': 1}, # *CH + (H+ + e-) → *CH2
            {'*CH3':  +1, '*CH2':  -1, 'H2': -1/2, 'e-': 1, 'H+': 1}, # *CH2 + (H+ + e-) → *CH3
            {'*':     +1, 'CH4':   +1, '*CH3': -1, 'H2': -1/2, 'e-': 1, 'H+': 1}, # *CH3 + (H+ + e-) → CH4(g) + *
        ],
    },
    "co_to_ch3oh": {
        "equilibrium_potential": 0.10,   # V vs RHE (CO(g)/CH3OH(aq))
        "n_electrons": 4,
        "pin_step": 0,                   # close the CO adsorption step (see module docstring)
        "steps": [
            {},
            {'*CO':    +1, '*':      -1, 'CO': -1, 'e-': 0, 'H+': 0},  # CO(g) + * → *CO (chemical adsorption, closed by the pin)
            {'*CHO':   +1, '*CO':    -1, 'H2': -1/2, 'e-': 1, 'H+': 1},
            {'*CHOH':  +1, '*CHO':   -1, 'H2': -1/2, 'e-': 1, 'H+': 1},
            {'*CH2OH': +1, '*CHOH':  -1, 'H2': -1/2, 'e-': 1, 'H+': 1},
            {'*':      +1, 'CH3OH':  +1, '*CH2OH': -1, 'H2': -1/2, 'e-': 1, 'H+': 1}, # *CH2OH + (H+ + e-) → CH3OH(aq) + * (computed molecule)
        ],
    },
    # Full CO2 -> CH4 chain: co2_to_co (CO2 -> *COOH -> *CO) spliced onto
    # co_to_ch4 (*CO -> ... -> CH4). Mirrors the 'co2_to_ch4' ReactionPathway
    # in codes/files/adsorbates.py. Starts from CO2(g), so '*CO' need NOT be
    # supplied by the caller (unlike co_to_ch4); the *CO state is produced
    # internally at step 2.
    # U_eq = standard equilibrium potential of CO2 -> CH4 (8 e-) from dGf.
    "co2_to_ch4": {
        "equilibrium_potential": 0.17,   # V vs RHE (CO2/CH4, standard dGf)
        "n_electrons": 8,
        "steps": [
            {},
            {'*COOH': +1, '*':   -1, 'CO2': -1, 'H2': -1/2, 'e-': 1, 'H+': 1}, # CO2(g) + * + (H+ + e-) → *COOH
            {'*CO':   +1, 'H2O': +1, '*COOH': -1, 'H2': -1/2, 'e-': 1, 'H+': 1}, # *COOH + (H+ + e-) → *CO + H2O
            {'*CHO':  +1, '*CO':   -1, 'H2': -1/2, 'e-': 1, 'H+': 1}, # *CO + (H+ + e-) → *CHO
            {'*CHOH': +1, '*CHO':  -1, 'H2': -1/2, 'e-': 1, 'H+': 1}, # *CHO + (H+ + e-) → *CHOH
            {'*CH':   +1, 'H2O':   +1, '*CHOH': -1, 'H2': -1/2, 'e-': 1, 'H+': 1}, # *CHOH + (H+ + e-) → *CH + H2O
            {'*CH2':  +1, '*CH':   -1, 'H2': -1/2, 'e-': 1, 'H+': 1}, # *CH + (H+ + e-) → *CH2
            {'*CH3':  +1, '*CH2':  -1, 'H2': -1/2, 'e-': 1, 'H+': 1}, # *CH2 + (H+ + e-) → *CH3
            {'*':     +1, 'CH4':   +1, '*CH3': -1, 'H2': -1/2, 'e-': 1, 'H+': 1}, # *CH3 + (H+ + e-) → CH4(g) + *
        ],
    },
    # Full CO2 -> CH3OH chain: co2_to_co spliced onto co_to_ch3oh. Mirrors the
    # 'co2_to_ch3oh' ReactionPathway in codes/files/adsorbates.py.
    # U_eq = standard equilibrium potential of CO2(g) -> CH3OH(aq) (6 e-) from dGf.
    "co2_to_ch3oh": {
        "equilibrium_potential": 0.03,   # V vs RHE (CO2(g)/CH3OH(aq), standard dGf)
        "n_electrons": 6,
        "pin_step": 0,                   # close the CO2 activation step, like co_to_ch3oh (see module docstring)
        "steps": [
            {},
            {'*COOH':  +1, '*':   -1, 'CO2': -1, 'H2': -1/2, 'e-': 1, 'H+': 1}, # CO2(g) + * + (H+ + e-) → *COOH (closed by the pin)
            {'*CO':    +1, 'H2O': +1, '*COOH': -1, 'H2': -1/2, 'e-': 1, 'H+': 1}, # *COOH + (H+ + e-) → *CO + H2O(l)
            {'*CHO':   +1, '*CO':    -1, 'H2': -1/2, 'e-': 1, 'H+': 1},
            {'*CHOH':  +1, '*CHO':   -1, 'H2': -1/2, 'e-': 1, 'H+': 1},
            {'*CH2OH': +1, '*CHOH':  -1, 'H2': -1/2, 'e-': 1, 'H+': 1},
            {'*':      +1, 'CH3OH':  +1, '*CH2OH': -1, 'H2': -1/2, 'e-': 1, 'H+': 1}, # *CH2OH + (H+ + e-) → CH3OH(aq) + * (computed molecule)
        ],
    },
    # C-C coupling route, decoupled from CO2 activation exactly like co_to_ch4 /
    # co_to_ch3oh: it starts from two CO(g) adsorbing as *CO (CO2 -> *CO is
    # co2_to_co); the pin closes that adsorption step.
    #     2 CO(g) + 8 (H+ + e-) -> C2H4(g) + 2 H2O
    # U_eq is the CO/C2H4 couple from standard dGf (0.17 V) and the 8 e- per
    # C2H4 are what the steps deliver (0 + 3 + 5). There is deliberately no
    # CO2 -> C2H4 pathway: splicing ONE CO2 -> *CO onto a tail that consumes
    # TWO *CO cannot be balanced in carbon or electrons.
    # NOTE: coarse route. The *OCCO -> *CCHO -> C2H4 tail collapses the eight
    # (H+ + e-) transfers into two lumped multi-electron steps (released O
    # routed to H2O). They enter eta per electron (dG / 3, dG / 5), which is
    # only their average: a single hard transfer inside a lumped step is not
    # seen, so the overpotential is QUALITATIVE. The C-C coupling is chemical.
    "co_to_c2h4": {
        "equilibrium_potential": 0.17,   # V vs RHE (CO/C2H4, standard dGf)
        "n_electrons": 8,
        "pin_step": 0,                   # close the CO adsorption step (see module docstring)
        "steps": [
            {},
            {'*CO':   +2, '*': -2, 'CO': -2, 'e-': 0, 'H+': 0},  # 2 CO(g) + 2* → 2 *CO (chemical adsorption, closed by the pin)
            {'*OCCO': +1, '*': +1, '*CO': -2, 'e-': 0, 'H+': 0}, # 2*CO → *OCCO + * (C-C coupling, frees a site)
            {'*CCHO': +1, 'H2O': +1, '*OCCO': -1, 'H2': -1.5, 'e-': 3, 'H+': 3}, # *OCCO + 3(H+ + e-) → *CCHO + H2O (lumped)
            {'*':     +1, 'C2H4': +1, 'H2O': +1, '*CCHO': -1, 'H2': -2.5, 'e-': 5, 'H+': 5}, # *CCHO + 5(H+ + e-) → C2H4(g) + H2O + * (lumped)
        ],
    },
}


def calculate_co2rr_overpotential(adsorption_energies, pathway_name):
    """Calculate CO2RR overpotential using the CHE model.

    Parameters
    ----------
    adsorption_energies : dict
        DFT or ML energies of surface intermediates. Required keys depend
        on the pathway. 'co2_to_co' and the routes starting from CO(g)
        ('co_to_ch4', 'co_to_ch3oh', 'co_to_c2h4') need '*CO' and the CO(g)
        reference 'CO'; in 'co2_to_co' a missing '*CO' (desorbed) counts at
        the gas level.
    pathway_name : str
        One of: 'co2_to_co', 'co2_to_hcooh', 'co_to_ch4',
                'co_to_ch3oh', 'co_to_c2h4', 'co2_to_ch4', 'co2_to_ch3oh'.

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
        adsorption_energies.
    """
    if pathway_name not in CO2RR_PATHWAYS:
        raise ValueError(
            f"Unsupported CO2RR pathway: '{pathway_name}'. "
            f"Supported: {list(CO2RR_PATHWAYS.keys())}"
        )

    # Gas-phase references (CO2, H2, H2O, CH4, ...) are computed per-molecule
    # from molecular_references/*.vasp and arrive inside adsorption_energies
    # alongside the surface intermediates and the clean slab. ZPE is added
    # uniformly below via _ZPE, so the stored energies are raw electronic.
    pathway = CO2RR_PATHWAYS[pathway_name]
    return che_overpotential(
        pathway["steps"], adsorption_energies, _ZPE,
        pathway["equilibrium_potential"], reduction=True,
        n_electrons=pathway["n_electrons"], pin_total=True,
        pin_step=pathway.get("pin_step", -1),
        gas_limit=pathway.get("gas_limit"),
    )
