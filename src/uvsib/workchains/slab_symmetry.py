"""Do the two sides of a slab expose the same surface?

``generate_all_slabs`` (``codes/files/slab_generate.py``) is called without
``symmetrize``, so it returns one slab per termination shift with the bulk
composition. For elemental metals both sides are then the same surface; for
compounds they often are not (rutile (110): O missing on top, extra O at the
bottom; perovskite (001): AO on one side, BO2 on the other). Such a slab is a
poor model of either surface:

* its surface energy is the average of two different surfaces, so a
  high-energy side can hide behind a low-energy one in the facet ranking;
* adsorbates on the deficient side partly refill it, which gives too low an
  overpotential (oxide benchmarks of 2026-12-18 and 2026-12-23: SnO2 0.16 V
  on such a slab, against 1.3-1.8 V on regular ones).

``slab_is_symmetric`` counts a slab as having unequal sides only if both
tests say so:

1. pymatgen ``Slab.is_symmetric``: no symmetry operation maps one side onto
   the other (inversion, a mirror parallel to the surface, a 2-fold axis in
   the surface plane, or an operation with a translation along the normal);
2. ``termination_fingerprint``: the atoms in the outer ``DEPTH`` A of the two
   sides differ in element or in their neighbours (element counts within
   ``BOND_SCALE`` x the sum of covalent radii).

Test 1 alone is too strict: it also flags slabs whose two sides are the same
surface on a different subsurface stacking (hexagonal polytypes of fcc metals,
layered PtO2, SnO2 (001); 15 of 119 metal slabs of the Dec 17 runs). Test 2
alone would do, but test 1 is the fast path and decides all slabs that really
are symmetric.

SurfaceBuilderWorkChain stores the result as ``DBSurface.attributes["symmetric"]``
and fills its MAX_NUM_SURF slots per bulk with symmetric slabs only; slabs with
unequal sides are used only for a bulk that has no symmetric slab at all (e.g.
stoichiometric perovskite (001)). AdsorbatesWorkChain, AKMC and the pipeline
report read the flag through ``surface_symmetric``, which computes it for rows
stored before the flag existed.

No AiiDA / database imports, so the module can be tested on its own.
"""

SYMPREC = 0.1      # A; relaxed slabs keep their symmetry to ~0.01 A
DEPTH = 2.6        # A below the outermost atom that belong to a termination
BOND_SCALE = 1.2   # neighbours: d < BOND_SCALE * (r_cov,i + r_cov,j)


def _as_slab(slab):
    """pymatgen Slab from a Slab, a Slab.as_dict() or a Structure(.as_dict())."""
    from pymatgen.core import Structure
    from pymatgen.core.surface import Slab
    if isinstance(slab, Slab):
        return slab
    if isinstance(slab, dict):
        try:
            return Slab.from_dict(slab)
        except Exception:  # noqa: BLE001 -- not a full Slab dict: plain structure
            slab = Structure.from_dict(slab)
    return Slab(slab.lattice, slab.species, slab.frac_coords, miller_index=(0, 0, 1),
                oriented_unit_cell=slab, shift=0.0, scale_factor=None)


def termination_fingerprint(slab, depth=DEPTH, bond_scale=BOND_SCALE):
    """``(top, bottom)``: for each side, the sorted list of
    ``(element, ((neighbour element, count), ...))`` of the atoms within
    ``depth`` A of the outermost atom. The surface normal is the c axis."""
    import numpy as np
    from ase.data import covalent_radii
    from ase.neighborlist import neighbor_list
    from pymatgen.io.ase import AseAtomsAdaptor
    atoms = AseAtomsAdaptor.get_atoms(_as_slab(slab))
    # unwrap along c (the slab may straddle the cell boundary): put the
    # largest gap in fractional z, the vacuum, at the cell boundary
    frac = atoms.get_scaled_positions(wrap=True)
    order = np.sort(frac[:, 2])
    gaps = np.diff(np.concatenate([order, [order[0] + 1]]))
    cut = order[int(np.argmax(gaps))]
    frac[:, 2] = np.where(frac[:, 2] > cut + 1e-9, frac[:, 2] - 1, frac[:, 2])
    atoms.set_scaled_positions(frac)
    atoms.pbc = (True, True, False)
    z = atoms.positions @ (atoms.cell.reciprocal()[2] / np.linalg.norm(atoms.cell.reciprocal()[2]))
    numbers = atoms.numbers
    radii = covalent_radii[numbers]
    i, j, d = neighbor_list("ijd", atoms, float(2 * bond_scale * radii.max()))
    bonded = d < bond_scale * (radii[i] + radii[j])
    neigh = [dict() for _ in numbers]
    for a, b in zip(i[bonded], j[bonded]):
        neigh[a][int(numbers[b])] = neigh[a].get(int(numbers[b]), 0) + 1
    env = [(int(n), tuple(sorted(neigh[k].items()))) for k, n in enumerate(numbers)]
    top = sorted(env[k] for k in np.where(z > z.max() - depth)[0])
    bottom = sorted(env[k] for k in np.where(z < z.min() + depth)[0])
    return top, bottom


def slab_is_symmetric(slab, symprec=SYMPREC):
    """True if both sides of the slab are the same surface, False if not, None
    if the check could not be done (then nothing is filtered).

    ``slab``: pymatgen Slab, ``Slab.as_dict()`` (as in DBSurface.slab) or a
    Structure / structure dict whose c axis is the surface normal."""
    try:
        slab = _as_slab(slab)
        if slab.is_symmetric(symprec=symprec):
            return True
        top, bottom = termination_fingerprint(slab)
        return top == bottom
    except Exception:  # noqa: BLE001 -- advisory check, never fatal
        return None


def surface_symmetric(row, cache=None):
    """The flag of a DBSurface row: ``attributes["symmetric"]`` if stored,
    otherwise computed from ``row.slab`` (rows stored before 2026-12-23)."""
    if cache is not None and row.id in cache:
        return cache[row.id]
    flag = (row.attributes or {}).get("symmetric")
    if flag is None:
        flag = slab_is_symmetric(row.slab)
    if cache is not None:
        cache[row.id] = flag
    return flag


def prefer_symmetric(items, flag, limit=None):
    """Split ``items`` (already in the order to keep) into ``(kept, dropped)``.

    Kept: the items whose ``flag(item)`` is not False, up to ``limit``. Only if
    none is symmetric are the asymmetric ones kept instead (still up to
    ``limit``), so that a bulk with no symmetric slab keeps its surfaces.
    Dropped: everything else, in order."""
    sym = [x for x in items if flag(x) is not False]
    pool = sym if sym else list(items)
    kept = pool[:limit] if limit is not None else pool
    kept_ids = {id(x) for x in kept}
    return kept, [x for x in items if id(x) not in kept_ids]
