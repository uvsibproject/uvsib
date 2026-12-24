"""Most-stable-site reaction ladder and the lattice-oxygen check.

Single-site candidates (one row per adsorption site) put every intermediate on
the same starting site. The overpotential of the standard CHE analysis (e.g.
Norskov et al., J. Phys. Chem. B 108 (2004) 17886) uses instead the most stable
configuration of EACH intermediate on the surface. ``most_stable_sets`` builds
that ladder from all valid relaxed intermediates of one surface:

* intermediates are grouped by supercell repeat (same slab, same coverage, same
  clean-slab and gas references), never mixed across repeats;
* per species, the lowest-energy valid structure is taken, from complete sets
  and from the valid adsorbates of incomplete ("partial") sets alike;
* structures with an adsorbate O bonded to a lattice O of the slab
  (``lattice_oxygen_contact``) are left out: on oxides these are peroxo species
  (M-O-O*, O-O 1.3-1.5 A), not the M-O* / M-OH* / M-OOH* intermediates of the
  mechanism, and are often more stable, so the minimum would pick them.

The result has the same layout as a single-site adsorb_set, so the reaction
functions, the uncertainty work chain and AKMC read it unchanged.

No AiiDA / database imports here, so the module can be tested on its own.
"""

from ase.io import jsonio

# DBSurfaceMLAdsorbate.site_type of a most-stable-site ladder row, and the
# attributes["ladder"] values that tell the two kinds of rows apart (rows
# written before this flag existed have no "ladder" key: single site).
LADDER_MOST_STABLE = "most_stable"
LADDER_SINGLE_SITE = "single_site"

# An adsorbate O closer than this to a slab O is bonded to it (O-O 1.21 A in
# O2, 1.3-1.5 A in peroxo / superoxo species; >= 2.4 A for O* on a metal site
# next to a bridging O).
LATTICE_O_CUTOFF = 1.65


def ladder_kind(attributes):
    """``"most_stable"`` or ``"single_site"`` for a row's attributes."""
    return (attributes or {}).get("ladder") or LADDER_SINGLE_SITE


def is_surface_species(name):
    """Surface intermediate (``*O``, ``*OH``, ...), not the clean slab ``*``
    or a gas reference."""
    return bool(name) and name.startswith("*") and name != "*"


def lattice_oxygen_contact(atoms, n_slab, cutoff=LATTICE_O_CUTOFF):
    """Shortest distance (A) between an O of the adsorbate and an O of the
    slab, if it is below ``cutoff``; otherwise ``None``.

    The adsorbate is the atoms after the first ``n_slab`` (the order in which
    generate_adsorbed_structures builds them; ``n_slab`` = atoms of the clean
    slab of the same repeat). Returns ``None`` when the split is not possible
    or either part has no O (always on metal slabs)."""
    n = len(atoms)
    if not n_slab or n_slab >= n:
        return None
    numbers = atoms.get_atomic_numbers()
    ads_o = [i for i in range(n_slab, n) if numbers[i] == 8]
    slab_o = [i for i in range(n_slab) if numbers[i] == 8]
    if not ads_o or not slab_o:
        return None
    d = min(float(atoms.get_distances(i, slab_o, mic=True).min()) for i in ads_o)
    return d if d < cutoff else None


def _repeat_key(repeat):
    return tuple(int(x) for x in repeat)


def lattice_oxygen_flags(structures_json, cutoff=LATTICE_O_CUTOFF):
    """``{species: distance}`` for the intermediates of ONE set (its own
    ``"*"`` gives the slab size) whose adsorbate O is bonded to a slab O."""
    decoded = [jsonio.decode(x) for x in structures_json]
    n_clean = next((len(a) for a in decoded if a.info.get("adsorbate") == "*"), None)
    flags = {}
    for atoms in decoded:
        name = atoms.info.get("adsorbate")
        if is_surface_species(name):
            d = lattice_oxygen_contact(atoms, n_clean, cutoff)
            if d is not None:
                flags[name] = round(d, 3)
    return flags


def most_stable_sets(complete_sets, energy_key, partial_sets=(), clean_slabs=(),
                     gas_refs=(), cutoff=LATTICE_O_CUTOFF):
    """Most-stable-site ladders of one surface, one per supercell repeat.

    Parameters
    ----------
    complete_sets : list[dict]
        output.json ``"structures"``: complete sets, each with its gas refs and
        clean slab ``"*"``.
    energy_key : str
        ``atoms.info`` key of the energy (``"<model>_energy"``).
    partial_sets : list[dict]
        output.json ``"partial"``: valid adsorbates of incomplete sets (no
        references). Absent for jobs run before it existed.
    clean_slabs : list[dict]
        output.json ``"clean_slabs"``: ``{"repeat", "structure"}`` per repeat.
    gas_refs : list[str]
        output.json ``"gas_refs"``: encoded gas references.
    cutoff : float
        Lattice-O bond cutoff (A), see ``lattice_oxygen_contact``.

    Returns
    -------
    list[dict]
        Per repeat with at least one usable intermediate::

            {"site_type": "most_stable", "repeat": [nx, ny, nz],
             "ads_coord": {species: coord},
             "structures": [chosen intermediates + gas refs + clean slab],
             "energies": {species or ref: energy},
             "sources": {species: {"site_type", "ads_coord", "energy",
                                   "from": "complete" | "partial"}},
             "n_valid": {species: usable structures},
             "n_lattice_o": {species: structures left out (lattice-O bond)},
             "desorbed": {species: sets where it left into its gas}}

        ``desorbed`` counts the sets' ``"gas_limit"`` markers (a gas-limit
        adsorbate that desorbed, see ReactionPathway.gas_limit); such a
        species may take the gas level when it has no valid structure.

        ``energies`` is what the reaction function takes; a species with no
        usable structure is absent from it (the caller handles the KeyError).
    """
    groups = {}

    def group(repeat):
        key = _repeat_key(repeat)
        return groups.setdefault(key, {"repeat": list(key), "clean": None, "refs": {},
                                       "best": {}, "n_valid": {}, "n_lattice_o": {},
                                       "desorbed": {}})

    for item in clean_slabs or ():
        if item.get("repeat") is not None:
            group(item["repeat"])["clean"] = item["structure"]
    shared_refs = {}
    for enc in gas_refs or ():
        atoms = jsonio.decode(enc)
        shared_refs[atoms.info["adsorbate"]] = enc

    sources = [("complete", s) for s in complete_sets or ()] + \
              [("partial", s) for s in partial_sets or ()]
    decoded_sets = []
    for origin, s in sources:
        g = group(s["repeat"])
        for name in s.get("gas_limit") or ():
            g["desorbed"][name] = g["desorbed"].get(name, 0) + 1
        decoded = [(enc, jsonio.decode(enc)) for enc in s["structures"]]
        for enc, atoms in decoded:
            name = atoms.info.get("adsorbate")
            if name == "*" and g["clean"] is None:
                g["clean"] = enc
            elif name and not name.startswith("*"):
                g["refs"].setdefault(name, enc)
        decoded_sets.append((origin, s, g, decoded))

    for origin, s, g, decoded in decoded_sets:
        n_clean = len(jsonio.decode(g["clean"])) if g["clean"] else None
        for enc, atoms in decoded:
            name = atoms.info.get("adsorbate")
            if not is_surface_species(name):
                continue
            energy = atoms.info.get(energy_key)
            if energy is None:
                continue
            if n_clean is None:
                continue   # no clean slab for this repeat: unusable
            if lattice_oxygen_contact(atoms, n_clean, cutoff) is not None:
                g["n_lattice_o"][name] = g["n_lattice_o"].get(name, 0) + 1
                continue
            g["n_valid"][name] = g["n_valid"].get(name, 0) + 1
            best = g["best"].get(name)
            if best is None or energy < best["energy"]:
                g["best"][name] = {"energy": float(energy), "enc": enc,
                                   "site_type": s["site_type"], "ads_coord": s["ads_coord"],
                                   "from": origin}

    ladders = []
    for key in sorted(groups):
        g = groups[key]
        if not g["best"] or g["clean"] is None:
            continue
        refs = dict(shared_refs)
        refs.update(g["refs"])
        clean = jsonio.decode(g["clean"])
        energies = {name: b["energy"] for name, b in g["best"].items()}
        energies["*"] = clean.info[energy_key]
        for name, enc in refs.items():
            energies[name] = jsonio.decode(enc).info[energy_key]
        names = sorted(g["best"])
        ladders.append({
            "site_type": LADDER_MOST_STABLE,
            "repeat": g["repeat"],
            "ads_coord": {name: g["best"][name]["ads_coord"] for name in names},
            "structures": ([g["best"][name]["enc"] for name in names]
                           + list(refs.values()) + [g["clean"]]),
            "energies": energies,
            "sources": {name: {k: g["best"][name][k]
                               for k in ("site_type", "ads_coord", "energy", "from")}
                        for name in names},
            "n_valid": dict(g["n_valid"]),
            "n_lattice_o": dict(g["n_lattice_o"]),
            "desorbed": dict(g["desorbed"]),
        })
    return ladders
