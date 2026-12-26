"""
NOXRR (NOx Reduction Reaction) overpotential calculator.
Supported pathways
------------------
no_dissociative  : NO → N2  via N-O scission and N + N association (*O removed as water)
no_to_nh3_noh    : NO → NH3 via *NOH (early N-O cleavage)
no_to_nh3_nhoh   : NO → NH3 via *NHOH → *NH2OH hydroxylamine (late N-O cleavage)
no_to_n2o        : NO → N2O via *N2O2 coupling (*O removed as water)
no2_to_no        : NO2 → NO  (N-O scission, *O removed as water)
no3_to_nh3       : NO3- → NH3
no3_to_n2        : NO3- → N2 via *NOH (N-O cleaved as water, per N)

Descriptor (stored next to eta, never part of it)
-------------------------------------------------
nitrate adsorption free energy for the two NO3- pathways, see
``nitrate_adsorption_descriptor``. It is left out of eta because it has the
opposite potential dependence, but it can still limit the reaction: if its dG
at U_L is positive, no potential makes all steps downhill (the report warns).

Sources
-------
Liu, Richards, Singh & Goldsmith, ACS Catal. 9, 7052 (2019),
doi:10.1021/acscatal.9b02179
    Direct mechanism on stepped metals: N-O scission that leaves *O on the
    surface, *O removed as water, N + N association, N2O from two NO*; nitrate
    adsorption dG(U) = dG - eU.
    -> no_dissociative, no_to_n2o, no2_to_no, last step of no3_to_n2, descriptor
Wang et al., J. Am. Chem. Soc. 142, 5702 (2020), doi:10.1021/jacs.9b13347
    Order of the nitrate deoxygenation; nitrate adsorption limits Cu; 0.69 V vs
    RHE at pH 14. NOT the electron count per step used here: its first
    deoxygenation starts from charged *NO3- and takes one electron, the next
    takes two (SI, p. S6). Here the adsorption releases one electron (neutral
    *NO3, as in Liu 2019, r1) and each net deoxygenation takes two. The count
    through *NO2 agrees; the step energies are not interchangeable.
    -> no3_to_nh3 and no3_to_n2 up to *NO, descriptor
Wang et al., Nano Energy 100, 107517 (2022), doi:10.1016/j.nanoen.2022.107517
    N-end route *NO -> *NOH -> *N -> *NH -> *NH2 -> *NH3 -> NH3(g).
    -> no_to_nh3_noh, tail of no3_to_nh3, N-O cut of no3_to_n2
Yu et al., Adv. Energy Sustain. Res. 5, 2300284 (2024), doi:10.1002/aesr.202300284
    Review, background only: no step or value here relies on it.
Chen et al., Nat. Nanotechnol. 17, 759 (2022), doi:10.1038/s41565-022-01121-4
    Deoxygenation that leaves O*, removed as OH- at pH 14; 0.69 V vs RHE.
    -> oxygen handling of the scission routes, potential of no3_to_nh3
de Vooys et al., J. Catal. 202, 387 (2001), doi:10.1006/jcat.2001.3275
    NH3 forms from adsorbed NO; N2O is believed to form through a weakly
    adsorbed NO dimer.
    -> adsorbed *NO as first state of no_to_nh3_*, dimer of no_to_n2o
Duca et al., J. Am. Chem. Soc. 133, 10928 (2011), doi:10.1021/ja203234v
    N2 from nitrite on Pt(100) through adsorbed NH2 and NO. Background only: this
    route is not implemented and does not support the N + N association.
Halder, Sen & Roy, Commun. Chem. 9, 58 (2026), doi:10.1038/s42004-025-01864-w
    Review; N-end route (eqs 13-17) and hydroxylamine route with release of
    NH2OH (eqs 18-20), used for the order of the intermediates only; 0.69 V (NH3)
    and 1.25 V (N2) vs RHE.
    -> no_to_nh3_noh, no_to_nh3_nhoh, potentials of no3_to_nh3 and no3_to_n2
"""

from uvsib.workchains.utils import load_zpe, che_overpotential

_ZPE = load_zpe("noxrr")

# Pathway definitions. See co2rr.py for convention notes: each dict is ONE
# elementary reaction (products +, reactants -); a consumed (H+ + e-) -> 'H2':
# -1/2, a released gas product -> +1, a consumed gas reactant -> -1.
# Steps are summed individually, never differenced (utils.che_overpotential).
# Every step also states its electron and proton counts, 'e-': n_e and
# 'H+': n_H (no energy; n_e == 0 marks a chemical step). Only steps with
# n_e > 0 set the limiting potential, each as dG / n_e; chemical steps are
# reported next to eta (utils.che_step_analysis).
# The nitrate routes start with the nitrate adsorption NO3- + * -> *NO3 + e-
# ('e-': -1: it releases an electron, against the reduction). The one electron
# is a formal charge-balancing convention for a neutral adsorbate-slab model;
# the physical charge transfer may differ from one. The pin (pin_step=0) closes
# this step, so the energy of the neutral NO3 radical cancels out of every dG
# and of eta (it stays only in the dE_vs_NO3 descriptor). *NO3 + 2(H+ + e-)
# -> *NO2 + H2O and *NO2 + 2(H+ + e-) -> *NO + H2O follow as computed NET 2 e-
# deoxygenations: they enter eta per electron, an average that can hide a
# harder single transfer (via *NO3H, *NO2H). Over the whole route NO3-
# takes one proton more than electrons (9 H+ / 8 e- to NH3, 6 H+ / 5 e- to N2).
#
# No pathway releases oxygen as a gas. Where an N-O bond is cut on the surface
# (no_dissociative, no_to_n2o, no2_to_no) the oxygen stays adsorbed as *O and
# leaves as water through two (H+ + e-), following the direct mechanism of
# Liu, Richards, Singh & Goldsmith, ACS Catal. 9, 7052 (2019). Those two
# transfers are what makes these routes electrochemical: NO/N2 1.68 V and
# NO/N2O 1.59 V from standard dGf. Scission, N + N association and desorption
# are chemical steps; a positive dG there is not removed by the potential.
# The NO -> NH3 routes start with NO adsorption and hydrogenate adsorbed *NO,
# as no3_to_nh3 does and as in de Vooys et al., J. Catal. 202, 387 (2001).
# *NH3 that is less stable than NH3(g), or that desorbed during relaxation, is
# counted as gas (gas limit), as in the NRR pathways: *NH2 + H+ + e- -> NH3(g)
# is then one electrochemical step. In the two NO -> NH3 pathways the pin
# closes the desorption, so in that case its residual enters that step.
NOXRR_PATHWAYS = {
    "no_dissociative": {
        # Written per nitrogen:  NO + 2 (H+ + e-) -> 1/2 N2 + H2O
        # (the coupling itself is 2 *N -> N2 + 2 *)
        "equilibrium_potential": 1.68,   # V vs RHE (NO/N2, standard dGf)
        "n_electrons": 2,
        "steps": [
            {},
            {'*NO': +1, '*':   -1, 'NO': -1, 'e-': 0, 'H+': 0}, # NO + * → *NO
            {'*N':  +1, '*O':  +1, '*NO': -1, '*': -1, 'e-': 0, 'H+': 0}, # *NO + * → *N + *O  (N-O scission)
            {'*OH': +1, '*O':  -1, 'H2': -1/2, 'e-': 1, 'H+': 1}, # *O + (H+ + e-) → *OH
            {'*':   +1, 'H2O': +1, '*OH': -1, 'H2': -1/2, 'e-': 1, 'H+': 1}, # *OH + (H+ + e-) → H2O + *
            {'N2': +1/2, '*':  +1, '*N': -1, 'e-': 0, 'H+': 0}, # *N → 1/2 N2(g) + *  (N + N association, per N)
        ],
    },
    "no_to_nh3_noh": {
        "equilibrium_potential": 0.70,   # V vs RHE (NO/NH3, standard dGf)
        "n_electrons": 5,                # NO + 5(H+ + e-) → NH3 + H2O
        "gas_limit": ["*NH3"],           # *NH3 above NH3(g) leaves (utils.che_overpotential)
        "steps": [
            {},
            {'*NO':   +1, '*':   -1, 'NO': -1, 'e-': 0, 'H+': 0}, # NO + * → *NO
            {'*NOH':  +1, '*NO': -1, 'H2': -1/2, 'e-': 1, 'H+': 1}, # *NO + (H+ + e-) → *NOH
            {'*N':    +1, 'H2O': +1, '*NOH': -1, 'H2': -1/2, 'e-': 1, 'H+': 1}, # *NOH + (H+ + e-) → *N + H2O
            {'*NH':   +1, '*N':  -1, 'H2': -1/2, 'e-': 1, 'H+': 1}, # *N  + (H+ + e-) → *NH
            {'*NH2':  +1, '*NH': -1, 'H2': -1/2, 'e-': 1, 'H+': 1}, # *NH + (H+ + e-) → *NH2
            {'*NH3':  +1, '*NH2': -1, 'H2': -1/2, 'e-': 1, 'H+': 1}, # *NH2 + (H+ + e-) → *NH3
            {'*':     +1, 'NH3': +1, '*NH3': -1, 'e-': 0, 'H+': 0}, # *NH3 → NH3(g) + *
        ],
    },
    "no_to_nh3_nhoh": {
        # Modelled surface-retained variant: hydroxylamine stays adsorbed and is
        # reduced there. In Halder et al. (2026, eqs 18-20) it is released and then
        # reduced.
        "equilibrium_potential": 0.70,   # V vs RHE (NO/NH3, standard dGf)
        "n_electrons": 5,                # NO + 5(H+ + e-) → NH3 + H2O
        "gas_limit": ["*NH3"],           # *NH3 above NH3(g) leaves (utils.che_overpotential)
        "steps": [
            {},
            {'*NO':    +1, '*':   -1, 'NO': -1, 'e-': 0, 'H+': 0}, # NO + * → *NO
            {'*NOH':   +1, '*NO': -1, 'H2': -1/2, 'e-': 1, 'H+': 1}, # *NO + (H+ + e-) → *NOH
            {'*NHOH':  +1, '*NOH': -1, 'H2': -1/2, 'e-': 1, 'H+': 1}, # *NOH + (H+ + e-) → *NHOH
            {'*NH2OH': +1, '*NHOH': -1, 'H2': -1/2, 'e-': 1, 'H+': 1}, # *NHOH + (H+ + e-) → *NH2OH (hydroxylamine)
            {'*NH2':   +1, 'H2O': +1, '*NH2OH': -1, 'H2': -1/2, 'e-': 1, 'H+': 1}, # *NH2OH + (H+ + e-) → *NH2 + H2O (late N-O cleavage)
            {'*NH3':   +1, '*NH2': -1, 'H2': -1/2, 'e-': 1, 'H+': 1}, # *NH2 + (H+ + e-) → *NH3
            {'*':      +1, 'NH3': +1, '*NH3': -1, 'e-': 0, 'H+': 0}, # *NH3 → NH3(g) + * (chemical desorption)
        ],
    },
    "no_to_n2o": {
        # 2 NO + 2 (H+ + e-) -> N2O + H2O
        # Liu et al. (2019) write the coupling as one step, 2 *NO -> *N2O + *O
        # (r8). Wang et al. (2022, Fig. 2) have a separate dimer, *N2O2, that is
        # protonated next. Model choices here: the cis start, the split of the
        # dimer without protonation, the stop at N2O.
        "equilibrium_potential": 1.59,   # V vs RHE (NO/N2O, standard dGf)
        "n_electrons": 2,
        "steps": [
            {},
            {'*NO':   +2, '*':  -2, 'NO': -2, 'e-': 0, 'H+': 0}, # 2 NO + 2 * → 2 *NO
            {'*N2O2': +1, '*':  +1, '*NO': -2, 'e-': 0, 'H+': 0}, # 2 *NO → *N2O2 + *  (dimer, started cis and N-down; the * balances the surface states)
            {'*N2O':  +1, '*O': +1, '*N2O2': -1, '*': -1, 'e-': 0, 'H+': 0}, # *N2O2 + * → *N2O + *O  (N-O scission of the dimer)
            {'*OH':   +1, '*O': -1, 'H2': -1/2, 'e-': 1, 'H+': 1}, # *O + (H+ + e-) → *OH
            {'*':     +1, 'H2O': +1, '*OH': -1, 'H2': -1/2, 'e-': 1, 'H+': 1}, # *OH + (H+ + e-) → H2O + *
            {'*':     +1, 'N2O': +1, '*N2O': -1, 'e-': 0, 'H+': 0}, # *N2O → N2O(g) + *
        ],
    },
    "no2_to_no": {
        "equilibrium_potential": 1.05,   # V vs RHE (NO2/NO, standard dGf)
        "n_electrons": 2,
        "steps": [
            {},
            {'*NO': +1, '*O': +1, '*': -2, 'NO2': -1, 'e-': 0, 'H+': 0}, # NO2 + 2 * → *NO + *O  (net step: adsorption and N-O scission)
            {'*OH': +1, '*O':  -1, 'H2': -1/2, 'e-': 1, 'H+': 1}, # *O + (H+ + e-) → *OH
            {'*':   +1, 'H2O': +1, '*OH': -1, 'H2': -1/2, 'e-': 1, 'H+': 1}, # *OH + (H+ + e-) → H2O + *
            {'*':   +1, 'NO':  +1, '*NO': -1, 'e-': 0, 'H+': 0}, # *NO → NO(g) + *
        ],
    },
    "no3_to_nh3": {
        # U_eq is the NO3-(aq)/NH3(g) couple, i.e. the product the last step
        # releases:  NO3- + 9 H+ + 8 e- -> NH3(g) + 3 H2O(l),  0.80 V at pH 0
        # (standard dGf). The former 0.88 V is the NH4+ couple (10 H+) and
        # silently made the closed step *NH3 + H+ -> NH4+(aq). With 9 H+ per
        # 8 e- the couple shifts -7.4 mV/pH on the RHE scale, so the 0.69 V vs
        # RHE quoted in the eNO3RR literature (Halder, Sen & Roy, Commun. Chem.
        # 9, 58 (2026)) is this same couple at pH 14 (about 0.70 V), not an
        # aqueous-NH3 value. eta is calculated at pH 0. The shift enters
        # eta = U_eq - U_L: U_L does not move on the RHE scale, so eta at pH 14
        # would be 0.10 V lower, while the nitrate adsorption would be 0.83 eV
        # more uphill at the same potential vs RHE.
        #
        # pin_step=0: the thermodynamic pin closes the nitrate ADSORPTION
        # NO3- + * -> *NO3 + e- instead of the NH3 release. 'NO3' is a neutral
        # gas-phase radical standing in for NO3-(aq) + H+ - 1/2 H2 (~2.3 eV
        # apart by experimental dGf), so that step is the one that cannot be
        # computed. Closing it puts the experimental nitrate reference (and the
        # pH dependence of the couple) where it belongs. The adsorption
        # releases an electron, against the reduction (counter-current,
        # 'e-': -1), so it is not part of eta: the pin residual stays out of eta,
        # and the first reduction *NO3 -> *NO2 is computed from the energies
        # (Liu et al. 2019, Wang et al. 2020). The adsorption free energy is
        # reported as the nitrate_adsorption descriptor.
        "equilibrium_potential": 0.80,   # V vs RHE (NO3-/NH3(g), standard dGf, pH 0)
        "n_electrons": 8,
        "pin_step": 0,
        "gas_limit": ["*NH3"],           # *NH3 above NH3(g) leaves (utils.che_overpotential)
        "steps": [
            {},
            {'*NO3': +1, '*': -1, 'NO3': -1, 'e-': -1, 'H+': 0},                     # NO3- + * → *NO3 + e- (nitrate adsorption; counter-current, closed by the pin)
            {'*NO2': +1, 'H2O': +1, '*NO3': -1, 'H2': -1.0, 'e-': 2, 'H+': 2},       # *NO3 + 2(H+ + e-) → *NO2 + H2O (2 e-)
            {'*NO':  +1, 'H2O': +1, '*NO2': -1, 'H2': -1.0, 'e-': 2, 'H+': 2}, # *NO2 + 2(H+ + e-) → *NO + H2O (2 e-)
            {'*NOH': +1, '*NO':  -1, 'H2': -1/2, 'e-': 1, 'H+': 1},
            {'*N':   +1, 'H2O': +1, '*NOH': -1, 'H2': -1/2, 'e-': 1, 'H+': 1},
            {'*NH':  +1, '*N':   -1, 'H2': -1/2, 'e-': 1, 'H+': 1},
            {'*NH2': +1, '*NH':  -1, 'H2': -1/2, 'e-': 1, 'H+': 1},
            {'*NH3': +1, '*NH2': -1, 'H2': -1/2, 'e-': 1, 'H+': 1},
            {'*':    +1, 'NH3': +1, '*NH3': -1, 'e-': 0, 'H+': 0},
        ],
    },
    "no3_to_n2": {
        # Written per nitrogen:  NO3- + 6 H+ + 5 e- -> 1/2 N2 + 3 H2O,
        # 1.25 V at pH 0 (standard dGf). Every oxygen leaves as H2O.
        #
        # N-O is cleaved through *NOH, exactly as in no3_to_nh3 (the N-end
        # route: Wang et al., Nano Energy 100, 107517 (2022), Fig. 2). The
        # former step
        # '*NO -> *N + O' released the last oxygen as 1/2 O2: the two (H+ + e-)
        # that reduce it to water were missing, so the steps delivered 3 e- per
        # N while the pin assumed 5. The last step is now per N like the others
        # (it was 2 *N -> N2, which one NO3- cannot feed).
        #
        # A DIFFERENT N-O CUT EXISTS and is not implemented here: Liu, Richards,
        # Singh & Goldsmith, ACS Catal. 9, 7052 (2019) dissociate NO on the
        # surface, *NO + * -> *N + *O, and remove the oxygen as water,
        # *O -> *OH -> H2O (the middle steps of no_dissociative). Same electron
        # count. The N + N association in the last step below is theirs.
        #
        # pin_step=0 for the same reason as in no3_to_nh3: 'NO3' is a neutral
        # gas-phase stand-in for NO3-(aq), so the nitrate adsorption is the
        # step fixed by experiment (counter-current, not part of eta) and N2
        # release keeps its computed value.
        # 6 H+ per 5 e- makes the couple shift -11.8 mV/pH on the RHE scale
        # (1.08 V at pH 14).
        "equilibrium_potential": 1.25,   # V vs RHE (NO3-/N2, standard dGf, pH 0)
        "n_electrons": 5,
        "pin_step": 0,
        "steps": [
            {},
            {'*NO3': +1, '*': -1, 'NO3': -1, 'e-': -1, 'H+': 0},                     # NO3- + * → *NO3 + e- (nitrate adsorption; counter-current, closed by the pin)
            {'*NO2': +1, 'H2O': +1, '*NO3': -1, 'H2': -1.0, 'e-': 2, 'H+': 2},       # *NO3 + 2(H+ + e-) → *NO2 + H2O (2 e-)
            {'*NO':  +1, 'H2O': +1, '*NO2': -1, 'H2': -1.0, 'e-': 2, 'H+': 2}, # *NO2 + 2(H+ + e-) → *NO + H2O (2 e-)
            {'*NOH': +1, '*NO':  -1, 'H2': -1/2, 'e-': 1, 'H+': 1},   # *NO + (H+ + e-) → *NOH
            {'*N':   +1, 'H2O': +1, '*NOH': -1, 'H2': -1/2, 'e-': 1, 'H+': 1}, # *NOH + (H+ + e-) → *N + H2O (N-O cleaved, O leaves as water)
            {'N2': +1/2, '*':   +1, '*N':   -1, 'e-': 0, 'H+': 0},    # *N → 1/2 N2(g) + *  (N-N coupling, per N)
        ],
    },
}


def calculate_noxrr_overpotential(adsorption_energies, pathway_name):
    """Calculate NOXRR overpotential using the CHE model.

    Parameters
    ----------
    adsorption_energies : dict
        DFT or ML energies of surface intermediates. Required keys depend
        on the pathway (e.g. '*NO', '*N', '*NH3', etc.).
    pathway_name : str
        One of: 'no_dissociative', 'no_to_nh3_noh', 'no_to_nh3_nhoh',
                'no_to_n2o', 'no2_to_no', 'no3_to_nh3', 'no3_to_n2'.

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
    if pathway_name not in NOXRR_PATHWAYS:
        raise ValueError(
            f"Unsupported NOXRR pathway: '{pathway_name}'. "
            f"Supported: {list(NOXRR_PATHWAYS.keys())}"
        )

    # Gas-phase references (NO, NO2, NO3, N2, N2O, NH3, H2, H2O) are computed
    # per-molecule from molecular_references/*.vasp and arrive inside
    # adsorption_energies alongside the surface intermediates and clean slab.
    # ZPE is added inside che_overpotential, so the stored energies are raw
    # electronic.
    pathway = NOXRR_PATHWAYS[pathway_name]
    return che_overpotential(
        pathway["steps"], adsorption_energies, _ZPE,
        pathway["equilibrium_potential"], reduction=True,
        n_electrons=pathway["n_electrons"], pin_total=True,
        pin_step=pathway.get("pin_step", -1),
        gas_limit=pathway.get("gas_limit"),
    )


def nitrate_adsorption_descriptor(adsorption_energies, pathway_name, overpotential, dg_steps):
    """Nitrate adsorption free energy of the NO3- pathways, as a descriptor.

    The step is  NO3-(aq) + * -> *NO3 + e-,  the first step of no3_to_nh3 and
    no3_to_n2. It releases an electron, so it runs against the reduction
    steps with potential,

        dG_ads(U) = dG_ads(0 V) - e U                     (U vs RHE)

    (Liu et al., ACS Catal. 9, 7052 (2019)), and is left out of eta
    (a counter-current step, 'e-': -1). It can still limit the reaction: if
    ``dG_at_U_L`` is positive, no potential makes all steps downhill. Liu et al. and Wang et al., J. Am.
    Chem. Soc. 142, 5702 (2020) use it as the activity descriptor; the latter
    find it to be the potential-determining step on Cu, and Wang et al.,
    Nano Energy 100, 107517 (2022) screen on dG_ads < 0.

    The pin (pin_step=0) closes this step, so dG_ads(0 V) = dg_steps[0]
    carries the experimental nitrate reference. It also carries the residual
    of that pathway's closure, which differs between no3_to_nh3 and no3_to_n2
    by a constant: compare dG_ads within one pathway, and use dE_vs_NO3
    across pathways.

    Parameters
    ----------
    adsorption_energies : dict
        The energies handed to ``calculate_noxrr_overpotential``.
    pathway_name : str
    overpotential : float
        eta returned by ``calculate_noxrr_overpotential`` (V).
    dg_steps : list[float]
        Step free energies returned by ``calculate_noxrr_overpotential`` (eV).

    Returns
    -------
    dict
        ``{}`` for a pathway that does not start from nitrate, or when '*NO3'
        is not among the energies. Otherwise
        ``dG_0V``      dG_ads at 0 V vs RHE (eV)
        ``U_L``        limiting potential U_eq - eta (V vs RHE)
        ``dG_at_U_L``  dG_ads at U_L (eV). Positive: nitrate does not adsorb
                       spontaneously at the potential where the reduction
                       steps turn downhill, so no potential makes all steps
                       downhill.
        ``dE_vs_NO3``  E(*NO3) - E(*) - E(NO3), electronic, relative to the
                       neutral gas-phase NO3 of the job; independent of the
                       pin and of the pathway (eV)
    """
    pathway = NOXRR_PATHWAYS.get(pathway_name)
    if pathway is None or '*NO3' not in adsorption_energies:
        return {}
    first = next(step for step in pathway["steps"] if step)
    if first.get('NO3', 0) >= 0 or first.get('*NO3', 0) <= 0:
        return {}

    dg_ads_0 = dg_steps[0]          # NO3- + * -> *NO3 + e-, closed by the pin
    u_lim = pathway["equilibrium_potential"] - overpotential
    return {
        "dG_0V": float(dg_ads_0),
        "U_L": float(u_lim),
        "dG_at_U_L": float(dg_ads_0 - u_lim),
        "dE_vs_NO3": float(adsorption_energies['*NO3'] - adsorption_energies['*']
                           - adsorption_energies['NO3']),
    }


def noxrr_descriptors(adsorption_energies, pathway_name, overpotential, dg_steps):
    """Per-site descriptors of a NOXRR pathway, for ``attributes["descriptors"]``
    of the stored row. Empty for pathways that have none."""
    nitrate = nitrate_adsorption_descriptor(adsorption_energies, pathway_name, overpotential, dg_steps)
    return {"nitrate_adsorption": nitrate} if nitrate else {}
