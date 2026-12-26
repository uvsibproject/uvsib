import os
import yaml
from aiida.orm import load_code
from pymatgen.core.structure import Composition, Structure
from pymatgen.entries.computed_entries import ComputedStructureEntry
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.analysis.phase_diagram import PhaseDiagram
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer, SymmetryUndeterminedError
from uvsib.codes.utils import (get_element_entries, get_structures_from_mpdb_by_composition,
                               get_structures_from_mpdb_by_chemsys)
from uvsib.db.utils import query_structure, add_structures, get_chemical_systems, get_existing_mp_ids
from uvsib.workflows import settings


EHULL_SCAN = settings.EHULL_SCAN
EHULL_SCAN_CHEMSYS = settings.EHULL_SCAN_CHEMSYS
DFT_FUNC = settings.DFT_FUNC

matcher = StructureMatcher(
    ltol=0.3,
    stol=0.5,
    angle_tol=7,
    scale=True,
    attempt_supercell=False,
    allow_subset=False,
    primitive_cell=True,
)

def _read_yaml(path):
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)

_workchains_dir = os.path.join(settings.uvsib_directory,"workchains")
_ZPE_ALL: dict    = _read_yaml(os.path.join(_workchains_dir, "zpe_corrections.yaml"))

def load_zpe(reaction):
    """Return the ZPE correction dict (species name → ZPE correction (eV)) for the given reaction type ('oer', 'co2rr', 'noxrr')"""
    try:
        return dict(_ZPE_ALL[reaction])
    except:
        return None

# Keys of a pathway step dict that are electron / proton COUNTS, not species:
# they carry no energy and are skipped when the step free energy is summed.
ELECTRONS = 'e-'
PROTONS = 'H+'
_COUNT_KEYS = (ELECTRONS, PROTONS)


def step_species(step):
    """The species part of a pathway step dict: ``{species: coefficient}``
    without the ``'e-'`` / ``'H+'`` counts."""
    return {q: c for q, c in step.items() if q not in _COUNT_KEYS}


def step_counts(step):
    """``(n_e, n_H)`` of one pathway step: electrons and protons transferred in
    that elementary reaction. Every non-empty step must state both explicitly.

    ``n_e`` counts electrons in the direction of the pathway (consumed in a
    reduction, released in an oxidation): ``n_e > 0`` electrochemical step,
    ``n_e == 0`` chemical step, ``n_e < 0`` counter-current step, which
    transfers electrons AGAINST the pathway (e.g. NO3- + * -> *NO3 + e- in a
    reduction). ``n_H >= 0``."""
    try:
        n_e, n_h = step[ELECTRONS], step[PROTONS]
    except KeyError as missing:
        raise ValueError(f"pathway step {step} does not state its {missing.args[0]!r} count") from None
    if n_h < 0:
        raise ValueError(f"pathway step {step} has a negative proton count")
    return n_e, n_h


# Guide value (eV) above which an uphill CHEMICAL step is highlighted in the
# report. Transition-state theory, (kB T / h) exp(-dG / kB T), gives about one
# event per second and site at 300 K for a 0.75 eV BARRIER. The calculators give
# reaction free energies, which are only a lower bound of the barrier: a step
# above the value is likely slow at room temperature, a step below it is not
# proven fast. Display only; it never enters eta.
CHEMICAL_STEP_GUIDE_EV = 0.75


def step_equation(step):
    """Readable equation of a pathway step dict WITHOUT proton-electron pairs
    (chemical and counter-current steps), e.g. ``*CO → CO + *``. In a
    counter-current step the neutral 'NO3' stands for the nitrate ion."""
    n_e, _ = step_counts(step)

    def side(sign):
        terms = []
        for q, c in sorted(step_species(step).items(), key=lambda qc: qc[0] == "*"):   # bare * last
            if c * sign <= 0:
                continue
            n = abs(c)
            number = "" if n == 1 else "½ " if n == 0.5 else f"{n:g} "
            terms.append(number + ("NO3⁻" if q == "NO3" and n_e < 0 else q))
        return terms

    left, right = side(-1), side(+1)
    if n_e < 0:
        right.append("e⁻" if n_e == -1 else f"{-n_e:g} e⁻")
    return " + ".join(left) + " → " + " + ".join(right)


def step_warnings(reaction, reaction_path, dg_steps):
    """Uphill steps that eta does not contain, for the report:
    ``{"counter": {...}, "chemical": {...}}``, each with ``step`` (equation)
    and ``dG`` (eV, at U_L), a key only if that step is uphill. Computed from
    the stored step energies, so it also works for rows stored before
    ``counter_uphill_at_U_L`` existed. Empty for OER (no such steps)."""
    pathway = che_pathway(reaction, reaction_path) if dg_steps else None
    if pathway is None:
        return {}
    steps, reduction = pathway
    real = [s for s in steps if s]
    info = che_step_analysis(steps, dg_steps, reduction)
    found = {}
    if info["counter_uphill_at_U_L"]:
        found["counter"] = {"step": step_equation(real[info["max_counter_step"]]),
                            "dG": info["max_counter_dG_at_U_L"], "U_L": info["U_L"]}
    if info["max_chemical_dG"] is not None and info["max_chemical_dG"] > UPHILL_TOL_EV:
        found["chemical"] = {"step": step_equation(real[info["max_chemical_step"]]),
                             "dG": info["max_chemical_dG"]}
    return found


# dG (eV) up to which a step counts as not uphill (numerical noise only)
UPHILL_TOL_EV = 1e-6


def che_step_analysis(steps, dg_steps, reduction=True):
    """Split a CHE pathway into electrochemical and chemical steps.

    ``steps`` are the pathway's step dicts (a leading ``{}`` marker is
    ignored), ``dg_steps`` the step free energies at U = 0 V vs RHE that
    ``che_overpotential`` returned for them.

    Only an electrochemical step (``n_e > 0``) shifts with the electrode
    potential, by ``-/+ n_e e U``, so only those steps set the limiting
    potential, each divided by its own electron count:

        reduction:  U_L = min_i (-dG_i / n_i)     (most negative onset)
        oxidation:  U_L = max_i ( dG_i / n_i)

    A chemical step (``n_e == 0``) is the same at every potential. It is not
    an overpotential, but an uphill one can still stall the cycle, so it is
    reported here (``max_chemical_dG``) instead of being dropped.

    A counter-current step (``n_e < 0``) moves electrons against the pathway,
    so driving the pathway harder makes it MORE uphill: it can never be the
    step the potential is tuned to. It is reported with its free energy at
    the limiting potential, ``dG(U_L) = dG(0) + n_e e U_L`` (reduction) or
    ``dG(0) - n_e e U_L`` (oxidation); positive means it does not run at U_L.
    U_L is the potential most favourable to it among those at which every
    electrochemical step is downhill, so a positive value means that NO
    potential makes all steps downhill, however low eta is
    (``counter_uphill_at_U_L``).

    Returns a JSON-serialisable dict:

        ``pds``                index of the potential-determining step
        ``U_L``                limiting potential (V vs RHE)
        ``n_e``                electrons of every step
        ``dG_per_e``           dG_i / n_i of the electrochemical steps, None
                               for the chemical ones (eV)
        ``chemical_steps``     indices of the chemical steps
        ``max_chemical_dG``    largest chemical-step dG (eV), None if none
        ``max_chemical_step``  its index, None if none
        ``counter_steps``      indices of the counter-current steps
        ``counter_dG_at_U_L``  their dG at U_L (eV), same order
        ``max_counter_dG_at_U_L``  largest of them (eV), None if none
        ``max_counter_step``   its index, None if none
        ``counter_uphill_at_U_L``  True if it is positive: no potential makes
                               all steps downhill
    """
    real = [s for s in steps if s]
    if len(real) != len(dg_steps):
        raise ValueError(f"{len(real)} pathway steps but {len(dg_steps)} step free energies")
    n_e = [step_counts(s)[0] for s in real]
    per_e = [dg / n if n > 0 else None for dg, n in zip(dg_steps, n_e)]
    echem = [i for i, n in enumerate(n_e) if n > 0]
    if not echem:
        raise ValueError("pathway has no electrochemical step")
    # the largest dG/n sets U_L in both directions (reduction: most negative
    # -dG/n; oxidation: most positive dG/n)
    pds = max(echem, key=lambda i: per_e[i])
    u_lim = -per_e[pds] if reduction else per_e[pds]
    chemical = [i for i, n in enumerate(n_e) if n == 0]
    worst = max(chemical, key=lambda i: dg_steps[i]) if chemical else None
    counter = [i for i, n in enumerate(n_e) if n < 0]
    sign = 1.0 if reduction else -1.0
    counter_dg = [float(dg_steps[i] + sign * n_e[i] * u_lim) for i in counter]
    max_counter = max(counter_dg) if counter_dg else None
    return {
        "pds": pds,
        "U_L": float(u_lim),
        "n_e": list(n_e),
        "dG_per_e": [None if v is None else float(v) for v in per_e],
        "chemical_steps": chemical,
        "max_chemical_dG": None if worst is None else float(dg_steps[worst]),
        "max_chemical_step": worst,
        "counter_steps": counter,
        "counter_dG_at_U_L": counter_dg,
        "max_counter_dG_at_U_L": max_counter,
        "max_counter_step": counter[counter_dg.index(max_counter)] if counter_dg else None,
        "counter_uphill_at_U_L": max_counter is not None and max_counter > UPHILL_TOL_EV,
    }


def gas_limit_pairs(steps, gas_limit):
    """``[(species, chemical, neighbour, desorbs)]`` of a pathway's gas-limit
    species (see ``che_overpotential``): the index of the chemical step that
    exchanges ``species`` with its gas, the index of the electrochemical step
    on the other side of ``species``, and whether the chemical step releases
    the gas (``*CO -> CO(g)``, True) or consumes it (``O2 -> *O2``, False).
    Indices count the real steps (the ``{}`` marker not counted). A species
    exchanged more than once (NRR dissociative: two NH3 releases) gives one
    entry per exchange. Raises ValueError unless every step holding
    ``species`` belongs to exactly one such chemical + electrochemical pair."""
    real = [r for r in steps if r]
    pairs = []
    for species in gas_limit or ():
        holders = [i for i, r in enumerate(real) if species in step_species(r)]
        chem = [i for i in holders if step_counts(real[i])[0] == 0]
        if not chem or len(holders) != 2 * len(chem):
            raise ValueError(f"gas limit {species!r}: needs one electrochemical step per chemical step, "
                             f"found steps {holders}")
        for c in chem:
            desorbs = step_species(real[c])[species] < 0
            k = c - 1 if desorbs else c + 1
            if k not in holders or k in chem:
                raise ValueError(f"gas limit {species!r}: the electrochemical step must form it right "
                                 f"before its desorption, or consume it right after its adsorption")
            pairs.append((species, c, k, desorbs))
    return pairs


def che_overpotential(steps, local_energy, zpe, equilibrium_potential,
                      reduction=True, n_electrons=None, pin_total=False,
                      pin_step=-1, pin_species=None, gas_limit=None):
    """Free-energy diagram and thermodynamic overpotential for a CHE pathway.

    This is the shared core for every electrochemical reaction calculator
    (CO2RR / NOXRR / NRR / ORR / HER / CER); ``oer.py`` keeps its own
    energy-conserving closure (which ``pin_total`` below now generalises).

    Step dicts
    ----------
    ``steps`` is the list of elementary-reaction dictionaries from the
    pathway definition. Each dict maps a species to its **signed
    stoichiometric coefficient in that single elementary reaction**
    (products +, reactants -), and states explicitly how many electrons and
    protons that reaction transfers:

        'e-': n_e,  'H+': n_H      (n_H >= 0; n_e == 0: chemical step;
                                    n_e < 0: counter-current step, see
                                    che_step_analysis)

    A leading empty ``{}`` reference marker is tolerated and ignored. The
    counts carry no energy. CHE energy bookkeeping for the proton/ion couple
    stays in the species part:

        * one (H+ + e-) consumed (reduction step)  -> 'H2':  -1/2
        * one (H+ + e-) released (oxidation step)   -> 'H2':  +1/2
        * a released gas molecule (H2O, NH3, ...)   -> +1
        * a consumed gas reactant (NO, CO2, ...)    -> -1

    Each step free energy is evaluated **directly** from its own dict:

        dG_i = sum_q (E[q] + ZPE[q]) * coeff_q          (species only)

    Summing each dict on its own (never differencing consecutive dicts, which
    double-subtracts the shared intermediate) keeps every step bounded.

    Thermodynamic pin (``pin_total=True``, requires ``n_electrons``)
    ----------------------------------------------------------------
    Exactly as ``oer.py`` closes its O2-release step on
    ``G_OER_TOTAL = 4 * 1.23 = n_e * U_eq``, this anchors the *integrated* free
    energy of the whole pathway to the experimental total and back-solves one
    elementary step:

        G_total = (-1 if reduction else +1) * n_electrons * U_eq      # eV
        dG_pin  = G_total - sum(dG_other_steps)

    ``n_electrons`` must equal the sum of the steps' ``'e-'`` counts; this is
    checked whenever ``n_electrons`` is given, also without the pin (ORR). ``pin_step`` chooses WHICH step is back-solved (index into the
    real steps, the ``{}`` marker not counted; default -1 = the final release
    step). The closed step carries the whole reference residual of the
    pathway, so close the step that holds the species the calculation cannot
    describe -- the release step for O2 / CO / CH4-type products, but the
    nitrate-consuming FIRST step (``pin_step=0``) for NO3- reduction. Pinning
    does not remove reference error that sits in a non-closed step.

    Pin on a released product (``pin_species``, with ``pin_total=True``)
    -------------------------------------------------------------------
    A product released in more than one step (NRR: two NH3) is closed on all
    its releases alike, instead of on one step (``pin_step`` is then unused):

        residual = G_total - sum(dG_i)
        dG_i    += residual * coeff_i / sum(coeff)       (steps releasing it)

    This is the same as replacing the computed free energy of that molecule by
    the value the experimental total implies, so its computed energy cancels
    out of every step. The residual also holds whatever else separates the
    computed total from experiment (thermal and entropy terms, solvation,
    model error, also of the other molecules).

    Release limit (``gas_limit``, list of species)
    ----------------------------------------------
    For an adsorbed molecule that a chemical step exchanges with its gas
    (``*CO -> CO(g) + *`` in CO2 -> CO, ``O2 + * -> *O2`` in the associative
    ORR, ``*NH3 -> NH3 + *`` in NRR and in NO / NO3- -> NH3), the state on the path is the lower of the two:

        G_eff(*X) = min(G(*X), G(*) + G(X))      (a convention of the calculation)

    If the gas is lower, the electrochemical step next to *X goes straight
    to (or from) the gas: it takes over the chemical step's dG, which becomes
    0. The gas level is the one the chemical step implies, after the pin if
    that step is the closed one (CO2 -> CO: the experimental total, not the
    computed CO molecule). If *X is absent from ``local_energy`` (it desorbed
    at every try, see AdsorbatesWorkChain), the gas level is used; the merged
    step then does not need E(*X). ``gas_limit_used`` tells which species
    took the gas level.

    Overpotential
    -------------
    From the limiting potential of the electrochemical steps only, each
    divided by its electron count (``che_step_analysis``):

        reduction:  eta = U_eq - U_L,  U_L = min_i (-dG_i / n_i)
        oxidation:  eta = U_L - U_eq,  U_L = max_i ( dG_i / n_i)

    With one electron in every step this is the familiar PDS = max_i dG_i.
    Chemical and counter-current steps never set eta; ``che_step_analysis``
    reports them.

    Returns ``(overpotential, dg_steps, dg_cumulative)`` where ``dg_steps`` are
    the per-step free energies at U = 0 V (whole steps, not per electron) and
    ``dg_cumulative`` is their running sum ``[0, dG1, dG1+dG2, ...]`` at
    U = 0 V (matching oer.py).
    """
    real = [r for r in steps if r]          # skip the {} reference-state marker
    pairs = gas_limit_pairs(real, gas_limit)
    absent = {species for species, *_ in pairs if species not in local_energy}

    def step_dg(species_coeffs):
        return sum((local_energy[q] + zpe[q]) * coeff for q, coeff in species_coeffs.items())

    dg_steps = [0.0 if absent & set(step_species(r)) else step_dg(step_species(r)) for r in real]
    for species, c, k, _ in pairs:
        if species in absent:
            # both steps around the missing *X as one: *X cancels
            merged = dict(step_species(real[k]))
            for q, coeff in step_species(real[c]).items():
                merged[q] = merged.get(q, 0) + coeff
            dg_steps[k] = step_dg({q: v for q, v in merged.items() if abs(v) > 1e-12})
            dg_steps[c] = 0.0

    # A given n_electrons must match the steps (pinned or not): a pathway whose
    # cycle does not close is refused rather than silently evaluated.
    if n_electrons:
        counted = sum(step_counts(r)[0] for r in real)
        if abs(counted - n_electrons) > 1e-9:
            raise ValueError(f"steps transfer {counted} electrons, n_electrons is {n_electrons}")

    # OER-style thermodynamic pin (see docstring). Skipped when n_electrons is
    # None/0, i.e. the non-electrochemical nominal pathways.
    if pin_total and n_electrons:
        sign = -1.0 if reduction else 1.0
        g_total = sign * n_electrons * equilibrium_potential
        if pin_species is not None:
            released = [step_species(r).get(pin_species, 0) for r in real]
            if min(released) < 0 or sum(released) <= 0:
                raise ValueError(f"pin_species {pin_species!r} must be released, and never consumed, by the pathway")
            residual = g_total - sum(dg_steps)
            dg_steps = [dg + residual * c / sum(released) for dg, c in zip(dg_steps, released)]
        else:
            closed = range(len(dg_steps))[pin_step]   # normalises -1; IndexError if out of range
            dg_steps[closed] = g_total - sum(
                dg for i, dg in enumerate(dg_steps) if i != closed)

    # gas limit: the lower of *X and the gas state (after the pin, so a closed
    # chemical step gives the gas level of the experimental total)
    for species, c, k, desorbs in pairs:
        if species in absent or (dg_steps[c] < 0 if desorbs else dg_steps[c] > 0):
            dg_steps[k] += dg_steps[c]
            dg_steps[c] = 0.0

    u_lim = che_step_analysis(real, dg_steps, reduction)["U_L"]
    overpotential = (equilibrium_potential - u_lim) if reduction \
        else (u_lim - equilibrium_potential)

    dg_cumulative, running = [0.0], 0.0
    for d in dg_steps:
        running += d
        dg_cumulative.append(running)

    return overpotential, dg_steps, dg_cumulative


# reaction -> (module, *_PATHWAYS dict name, reduction?) of the reactions that
# run through che_overpotential (OER has its own calculator and no step dicts)
_CHE_REACTIONS = {
    "HER": ("her", "HER_PATHWAYS", True),
    "ORR": ("orr", "ORR_PATHWAYS", True),
    "CO2RR": ("co2rr", "CO2RR_PATHWAYS", True),
    "NRR": ("nrr", "NRR_PATHWAYS", True),
    "NOXRR": ("noxrr", "NOXRR_PATHWAYS", True),
    "CER": ("cer", "CER_PATHWAYS", False),
}


def che_gas_limit(reaction, reaction_path):
    """The gas-limit species of a CHE pathway (``[]`` if none / not CHE)."""
    entry = _CHE_REACTIONS.get((reaction or "").strip().upper())
    if entry is None:
        return []
    import importlib
    mod_name, dict_name, _ = entry
    pathways = getattr(importlib.import_module(f"uvsib.workchains.{mod_name}"), dict_name)
    spec = pathways.get((reaction_path or "").strip().lower()) or {}
    return list(spec.get("gas_limit") or [])


def gas_limit_used(reaction, reaction_path, energies, dg_steps):
    """Gas-limit species that took the gas level in one evaluated candidate:
    absent from ``energies``, or their chemical step came out as exactly 0
    (``che_overpotential`` sets it so when it merges)."""
    species = che_gas_limit(reaction, reaction_path)
    if not species or not dg_steps:
        return []
    steps, _ = che_pathway(reaction, reaction_path)
    used = [x for x, c, _, _ in gas_limit_pairs(steps, species)
            if x not in energies or dg_steps[c] == 0.0]
    return list(dict.fromkeys(used))   # once per species, also if released twice


def che_pathway(reaction, reaction_path):
    """``(steps, reduction)`` of a CHE pathway, or ``None`` for OER and for an
    unknown reaction / path."""
    entry = _CHE_REACTIONS.get((reaction or "").strip().upper())
    if entry is None:
        return None
    import importlib
    mod_name, dict_name, reduction = entry
    pathways = getattr(importlib.import_module(f"uvsib.workchains.{mod_name}"), dict_name)
    spec = pathways.get((reaction_path or "").strip().lower())
    if spec is None:
        return None
    return spec["steps"], reduction


def potential_determining_step(reaction, reaction_path, dg_steps):
    """Index of the step that sets eta. For the CHE reactions it comes from
    ``che_step_analysis`` (electrochemical steps only, per electron); for OER
    (one electron in every step) it is the largest step."""
    if not dg_steps:
        return None
    pathway = che_pathway(reaction, reaction_path)
    if pathway is None:
        return max(range(len(dg_steps)), key=lambda i: dg_steps[i])
    steps, reduction = pathway
    return che_step_analysis(steps, dg_steps, reduction)["pds"]


def get_primitive_cell(struct_dict):
    """Refine a structure dictionary into its primitive cell"""
    structure = Structure.from_dict(struct_dict)

    try:
        sga = SpacegroupAnalyzer(structure, symprec=0.05, angle_tolerance=5)
    except SymmetryUndeterminedError:
        print('Symmetry reduction failed')
        print(structure)
        return structure

    try:
        prim_struct = sga.get_primitive_standard_structure()
    except:
        prim_struct = sga.find_primitive() or structure

    return prim_struct

def get_output_as_entry(wch):
    """Extract structures and energies from an ML energy prediction calculation"""
    entries = []
    output_dict = wch.outputs.output_dict
    for indx, struct in enumerate(output_dict["structures"]):
        entries.append(ComputedStructureEntry(
            structure = Structure.from_dict(struct),
            energy = output_dict["energies"][indx])
        )
    return entries


def split_relax_output(wch, n_main):
    """Split one bundled relax job into ``(main_entries, ref_entries)``.

    Used when the elemental reference structures are appended after the main
    (generated / CSP) structures in a single relax CalcJob, so the MLIP is
    loaded once instead of in a separate reference job. The relax runner emits
    ``indices`` (the original input position of each converged structure), so
    inputs ``[0, n_main)`` are the main structures and ``[n_main, ...)`` the
    appended references. Splitting on the input index -- not the output
    position -- is robust to relax.py dropping non-converged structures.
    Falls back to output order if ``indices`` is absent (legacy jobs).
    """
    output_dict = wch.outputs.output_dict.get_dict()
    structs = output_dict.get("structures", [])
    energies = output_dict.get("energies", [])
    indices = output_dict.get("indices")
    if not indices or len(indices) != len(structs):
        indices = list(range(len(structs)))
    main, refs = [], []
    for struct, energy, idx in zip(structs, energies, indices):
        entry = ComputedStructureEntry(
            structure=Structure.from_dict(struct), energy=energy)
        (refs if idx >= n_main else main).append(entry)
    return main, refs

def unique_low_energy_chemsys(chemical_system, entries, ehull, min_n_return=None, element_entries=None):
    """Select the unique lowest-energy structures for a given chemical system.

    ``element_entries`` are the elemental hull endpoints to add. Pass the
    on-method MLIP references (``element_reference_entries``); when ``None`` the
    bundled DFT references are used (``DFT_FUNC`` selects GGA/r2SCAN) -- legacy
    behaviour, kept for backward compatibility.

    ``min_n_return``: if fewer than this many unique structures are within
    ``ehull``, pad with the next-lowest unique ones above it.
    """
    entries = list(entries)
    if "-" in chemical_system:
        elements = chemical_system.split("-")
        entries.extend(element_entries if element_entries is not None
                       else get_element_entries(elements, DFT_FUNC))
    pd = PhaseDiagram(entries)

    # sorted by e_above_hull so each duplicate group keeps its lowest-energy
    # copy and padding (min_n_return) takes the next most stable structures
    candidates = [(entry, pd.get_e_above_hull(entry)) for entry in pd.entries
                  if entry.composition.chemical_system == chemical_system]
    candidates.sort(key=lambda x: x[1])

    stable_entries = []
    existing_structs = []

    for entry, eh in candidates:
        if eh > ehull and len(stable_entries) >= (min_n_return or 0):
            break

        prim_struct = get_primitive_cell(entry.structure.as_dict())

        if any(matcher.fit(prim_struct, s) for s in existing_structs):
            continue

        existing_structs.append(prim_struct)
        stable_entries.append(entry)
    return stable_entries

def unique_low_energy_comp(chemical_formula, entries, ehull, min_n_return=None, element_entries=None):
    """Select the lowest-energy unique structures for a given chemical formula.

    ``element_entries``: elemental hull endpoints to add (the on-method MLIP
    references from ``element_reference_entries``); ``None`` -> bundled DFT
    references (legacy).
    """
    entries = list(entries)
    chemical_system = Composition(chemical_formula).chemical_system
    if "-" in chemical_system:
        elements = chemical_system.split("-")
        entries.extend(element_entries if element_entries is not None
                       else get_element_entries(elements, DFT_FUNC))
    pd = PhaseDiagram(entries)

    candidates = []
    existing_structs = []

    stable_entries = []
    ehulls = []

    for en in pd.entries:
        if en.composition.reduced_formula != chemical_formula:
            continue

        prim_struct = get_primitive_cell(en.structure.as_dict())
        if any(matcher.fit(prim_struct, s) for s in existing_structs):
            continue

        existing_structs.append(prim_struct)
        candidates.append((en, pd.get_e_above_hull(en)))

    candidates.sort(key=lambda x: x[1])

    for en, eh in candidates:
        if eh <= ehull:
            stable_entries.append(en)
            ehulls.append(eh)

    if min_n_return:
        if len(stable_entries) < min_n_return:
            for en, eh in candidates[len(stable_entries):min_n_return]:
                stable_entries.append(en)
                ehulls.append(eh)
    return stable_entries, ehulls

def _add_new_mpdb_structures(source, structures):
    """Store MPDB ``(structure_dict, mp_id)`` pairs whose mp_id is not in the
    database yet (as primitive cells, method DFT). Returns the number added."""
    known = get_existing_mp_ids([mp_id for _, mp_id in structures])
    new = [(s, mp_id) for s, mp_id in structures if not mp_id or mp_id not in known]
    if new:
        add_structures(source, "DFT",
                       [(get_primitive_cell(s).as_dict(), None) for s, _ in new],
                       mp_ids=[mp_id for _, mp_id in new])
    return len(new)

def competing_chemical_systems(chemical_formula):
    """Every multi-element subsystem of ``chemical_formula`` (elements are
    covered by the MPDB_ref references), including its own full system."""
    chemical_systems, _ = get_chemical_systems(chemical_formula)
    return [cs for cs in chemical_systems if "-" in cs]

def add_from_mpdb(chemical_formula):
    """Add missing stable and experimental structures and their reference elements from MPDB.

    With ``settings.MPDB_CHEMSYS_ENABLED``, also add the MPDB structures of
    every other composition in the target's subsystems (competing phases).
    A failed competing-phase query is not fatal: the hull then rests on the
    generated structures alone. Returns ``(n_competing_added, error)``.
    """
    results = query_structure({"composition": chemical_formula}, method = "DFT")
    existing_sources = {result.source for result in results}

    missing_stb = "MPDB_stb" not in existing_sources
    missing_exp = "MPDB_exp" not in existing_sources

    exp_structures = []
    stb_structures = []
    if missing_stb or missing_exp:
        stb_structures, exp_structures = (
            get_structures_from_mpdb_by_composition(
                chemical_formula,
                EHULL_SCAN,
            )
        )
    if missing_stb and stb_structures:
        _add_new_mpdb_structures("MPDB_stb", stb_structures)
    if missing_exp and exp_structures:
        _add_new_mpdb_structures("MPDB_exp", exp_structures)
    # add reference structures (elements)
    elements = Composition(chemical_formula).chemical_system.split("-")
    missing_el = []
    for el in elements:
        rows = query_structure({"chemsys": el}, method="DFT") or []

        if not any(row.source == "MPDB_ref" for row in rows):
            missing_el.append(el)

    el_entries = get_element_entries(missing_el, DFT_FUNC)
    el_structures = [(e.structure.as_dict(), None) for e in el_entries]
    add_structures("MPDB_ref", "DFT", el_structures)

    # competing phases: every composition of every multi-element subsystem
    if not settings.MPDB_CHEMSYS_ENABLED:
        return 0, None
    try:
        stb_structures, exp_structures = get_structures_from_mpdb_by_chemsys(
            competing_chemical_systems(chemical_formula), EHULL_SCAN_CHEMSYS)
    except Exception as exc:
        return 0, str(exc)
    n_added = (_add_new_mpdb_structures("MPDB_stb", stb_structures)
               + _add_new_mpdb_structures("MPDB_exp", exp_structures))
    return n_added, None

def get_code(model_key):
    """
    Helper to fetch builder.code, model_path, and device 
    """
    return load_code(settings.configs["codes"][model_key]["code_string"])

def get_model_device(ML_model):
    """Return (model_path, device) for the given ML model."""
    path_to_pretrained_models = settings.configs["models"]["path_to_pretrained_models"]
    model = settings.configs["models"][ML_model]
    model_path = os.path.join(path_to_pretrained_models, model)
    device = settings.configs["codes"][ML_model]["job_script"]["device"]
    return model, model_path, device

def get_ref_entries(chemical_formula, ML_model):
    el_entries = []
    missing = []
    elements = Composition(chemical_formula).chemical_system.split("-")
    for el in elements:
        rows = query_structure({"chemsys": el}, method = ML_model, source = "MPDB_ref")
        if rows:
            row = rows[0]
            struct = Structure.from_dict(row.structure)
            el_entries.append(
                    ComputedStructureEntry(
                    structure=struct,
                    energy=row.energy,
                    data={"struct_uuid": row.structure_uuid})
            )
        else:
            missing.append(el)
    if missing:
        el_entries.extend(get_element_entries(missing, DFT_FUNC))
    return el_entries, missing
