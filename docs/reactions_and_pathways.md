# Reactions and pathways

This document is the registry of (photo)electrocatalytic reactions and reaction
pathways implemented in `codes/files/adsorbates.py`, plus a list of natural
extensions that fit the same template. All implemented reactions follow the
computational hydrogen electrode (CHE) framework (Nørskov et al. 2004).

Site notation: \* denotes a vacant adsorption site and \*X the species X adsorbed
there. A site is a state of the surface, not necessarily one atom: it can involve
several surface atoms.

The dispatch entry point is `generate_adsorbed_structures(reaction, pathway_name)`
in `codes/files/adsorbates.py`.

## Molecular reference structures

Gas-phase / solid-state reference cells live in
`codes/files/molecular_references/` as VASP POSCARs and are loaded once at
import time. Provenance:

| Ref     | Source                              | Notes                              |
|---------|-------------------------------------|------------------------------------|
| h2      | Materials Project mp-* (P2_12_12_1) | Z=4                                |
| h2o     | Materials Project mp-* (Cmc2_1)     | Z=8 (ice-like)                     |
| n2      | Materials Project mp-* (P2_13)      | Z=4 (alpha-N2)                     |
| nh3     | Materials Project mp-* (P2_13)      | Z=4 (cubic ammonia)                |
| n2o     | Materials Project mp-* (Pnma)       | Z=4                                |
| co2     | Materials Project mp-* (Pa-3)       | Z=4 (dry ice)                      |
| ch4     | Materials Project mp-* (I-43m)      | Z=2                                |
| ch3oh   | hand-built gas-phase, 15 Å vacuum cube | equilibrium geometry, single molecule |
| cl2     | Materials Project mp-22848 (Cmce)   | Z=2, stable                        |
| o2      | Materials Project mp-723285 (P4_12_12) | Z=8, near-stable                |
| h2o2    | Materials Project mp-28015 (P4_12_12)  | Z=16                            |

When a new gas-phase reference is needed, prefer the Materials Project crystal
(matches the project's per-formula-unit-energy convention) and use a vacuum-cube
single molecule only when no MP entry is suitable.

---

# Currently implemented reactions

## OER — oxygen evolution
Dispatch key: `{"OER": None}` (pathway name not used).

Triggers OER computation and stores the overpotential in PostgreSQL. Single
4e⁻ associative pathway: `* → *OH → *O → *OOH → *` releasing O₂.

References
----------
Nørskov et al. *J. Phys. Chem. B* **108**, 17886 (2004).
Man et al. *ChemCatChem* **3**, 1159 (2011) — universal scaling on perovskites.
Rossmeisl et al. *J. Electroanal. Chem.* **607**, 83 (2007).

## CO2RR — CO₂ electroreduction
Dispatch key: `{"CO2RR": "<pathway_name>"}`.

Pathways implemented
--------------------
- ``'co2_to_co'``    : CO₂ → \*COOH → \*CO → CO(g), CO desorption explicit  (Au, Ag, Zn)
- ``'co2_to_hcooh'`` : CO₂ → \*OCHO → HCOOH(aq)                       (formate; Pd, In, Sn)
- ``'co_to_ch4'``    : CO(g) → \*CO → \*CHO → \*CHOH → \*CH → \*CH₂ → \*CH₃ → CH₄(g)  (Cu)
- ``'co_to_ch3oh'``  : CO(g) → \*CO → \*CHO → \*CHOH → \*CH₂OH → CH₃OH(aq)             (Cu, Mo)
- ``'co2_to_ch4'``   : full CO₂ → CH₄ chain on Cu
- ``'co2_to_ch3oh'`` : full CO₂ → CH₃OH(aq) chain on Cu/Mo
- ``'co_to_c2h4'``   : 2 CO(g) → 2 \*CO → \*OCCO → \*CCHO → C₂H₄(g)              (Cu, C–C coupling)

`co2_to_hcooh`: CO₂(g) + \* + H⁺ + e⁻ → \*OCHO, then \*OCHO + H⁺ + e⁻ → HCOOH(aq) + \*.
\*OCHO can bind through one O (monodentate) or both (bidentate), depending on the
surface; the equation is the same.
U_eq = −0.12 V vs RHE is the CO₂(g)/HCOOH(aq) couple: CO₂(g) + 2H⁺ + 2e⁻ → HCOOH(aq). The steps are closed on this experimental total, +2 × 0.12 = +0.24 eV, in step 2; the computed gas-phase HCOOH energy therefore cancels out, and no separate entropy or solvation term is added. Acid–base speciation, HCOOH(aq) ⇌ H⁺ + HCOO⁻(aq) with pKₐ ≈ 3.75 at 298.15 K, is not modelled: at neutral and alkaline pH the predominant dissolved product is formate, not HCOOH(aq).

`co_to_ch3oh`: U_eq = +0.10 V vs RHE is the CO(g)/CH₃OH(aq) couple: CO(g) + 4H⁺ + 4e⁻ → CH₃OH(aq). The steps are closed on this experimental total, −4 × 0.10 = −0.40 eV, in step 1; no separate entropy or solvation term is added. Step 5 is computed with the energy of the isolated CH₃OH molecule and is the same step, with the same ΔG, as step 6 of co2_to_ch3oh.

The methanol pathways considered here, `co_to_ch3oh` and `co2_to_ch3oh`, follow the
sequence \*CO → \*CHO → \*CHOH → \*CH₂OH → CH₃OH(aq). Alternative mechanisms involving
formaldehyde (\*CH₂O) and methoxy (\*CH₃O) intermediates may also be accessible,
depending on the catalyst, surface structure and reaction conditions. These
alternative pathways are not explicitly evaluated in the present screening. The
reported overpotentials therefore refer to the selected mechanism: they do not
establish its kinetic dominance, and an alternative route may have a lower
overpotential on some surfaces.

`co2_to_ch3oh`: U_eq = +0.03 V vs RHE is the CO₂(g)/CH₃OH(aq) couple: CO₂(g) + 6H⁺ + 6e⁻ → CH₃OH(aq) + H₂O(l). The steps are closed on this experimental total, −6 × 0.03 = −0.18 eV, in step 1; no separate entropy or solvation term is added. Steps 3 to 6 are identical to steps 2 to 5 of co_to_ch3oh. Step 1 therefore differs from step 1 of co2_to_co, which is closed on the CO desorption: do not compare η of these two pathways directly.

All step energies are ML energies plus zero-point energies, with no explicit −TΔS terms, so they are not complete finite-temperature free energies; only the pathway totals are fixed to experiment.

CO(g) is a gas species of its own (`molecular_references/co.vasp`): the
product of `co2_to_co` and the reactant of the `co_to_*` routes. Those
pathways carry an explicit chemical \*CO desorption / adsorption step, and the
thermodynamic pin closes it, so the gas-reference residual stays out of η
while E(\*CO) sets the neighbouring electrochemical step. The closed step is
reported as a chemical step; a strongly uphill \*CO → CO(g) marks CO
poisoning. In `co2_to_co`, \*CO that is less stable than CO(g) is counted as
released (release limit, see "Overpotential calculators"); the `co_to_*` routes
have no release limit, because there CO must bind to be reduced.

`co_to_c2h4`: only \*CCHO (\*C–CHO) is modelled, and structures that turn into
\*CHCO are rejected. For Cu(100), Peng et al., *Nat. Commun.* **13**, 1399 (2022),
find \*CHCO instead, so the intermediate used here may not be the one that forms
on copper.

References
----------
Peterson et al. *Energy Environ. Sci.* **3**, 1311 (2010).
Kuhl et al. *J. Am. Chem. Soc.* **136**, 14107 (2014).
Montoya et al. *ChemSusChem* **8**, 2180 (2015).
Goodpaster et al. *J. Phys. Chem. Lett.* **7**, 1471 (2016).

## NOXRR — NOx electroreduction
Dispatch key: `{"NOXRR": "<pathway_name>"}`. NOx covered: NO, NO₂, NO₃⁻.

Pathways implemented
--------------------
- ``'no_dissociative'`` : NO → \*NO → \*N + \*O → ½ N₂(g); \*O → \*OH → H₂O   (Ru, Rh, Ir)
- ``'no_to_nh3_noh'``   : NO → \*NO → \*NOH → \*N → \*NH → \*NH₂ → \*NH₃ → NH₃   (Cu, Fe)
- ``'no_to_nh3_nhoh'``  : NO → \*NO → \*NOH → \*NHOH → \*NH₂OH → \*NH₂ → \*NH₃ → NH₃   (Cu, hydroxylamine route)
- ``'no_to_n2o'``       : 2 NO → 2 \*NO → \*N₂O₂ → \*N₂O + \*O → N₂O(g); \*O → \*OH → H₂O   (Pt, Pd)
- ``'no2_to_no'``       : NO₂ → \*NO + \*O → NO(g); \*O → \*OH → H₂O   (prereduction step)
- ``'no3_to_nh3'``      : NO₃⁻ → \*NO₃ → \*NO₂ → \*NO → \*NOH → \*N → \*NH → \*NH₂ → \*NH₃ → NH₃   (eNO3RR, Cu)
- ``'no3_to_n2'``       : NO₃⁻ → \*NO₃ → \*NO₂ → \*NO → \*NOH → \*N → ½ N₂   (eNO3RR, Ru)

Oxygen split off in an N–O scission stays on the surface as \*O and leaves as
water through two (H⁺ + e⁻). No pathway releases oxygen as a gas.

``'no3_to_n2'`` cuts the N–O bond through \*NOH. A different cut exists and is
not implemented: Liu et al. (2019) dissociate NO on the surface,
\*NO + \* → \*N + \*O, and remove the oxygen as water (\*O → \*OH → H₂O), the
middle steps of ``'no_dissociative'``.

Descriptor
----------
For the two nitrate pathways the first step is the nitrate adsorption,
NO₃⁻ + \* → \*NO₃ + e⁻. The thermodynamic pin closes it (NO₃⁻ is represented
by a neutral NO₃ radical), and its free energy is stored with every row under
``attributes["descriptors"]["nitrate_adsorption"]`` with the keys ``dG_0V``,
``U_L``, ``dG_at_U_L`` and ``dE_vs_NO3``. It is left out of η: it releases an
electron (``'e-': -1``), ΔG(U) = ΔG(0 V) − eU, so a more negative potential
works against it (Liu 2019, Wang 2020, Wang 2022). It can still limit the
reaction: if ``dG_at_U_L`` is positive, no potential makes all steps downhill,
and the report marks η as a restricted score. The first reduction,
\*NO₃ + 2(H⁺ + e⁻) → \*NO₂ + H₂O, is computed from the energies. See
``nitrate_adsorption_descriptor`` in ``workchains/noxrr.py``.

Model conventions
-----------------
- U_eq of the nitrate pathways is for pH 0: 0.80 V vs RHE for NO₃⁻/NH₃(g) and
  1.25 V for NO₃⁻/N₂. They take up more H⁺ than e⁻ (9 per 8 and 6 per 5), so
  U_eq shifts by −7.4 and −11.8 mV per pH unit on the RHE scale. At pH 14, η
  would be about 0.10 and 0.17 V lower, and the nitrate adsorption 0.83 eV more
  uphill at the same potential vs RHE.
- NO₃⁻ + \* → \*NO₃ + e⁻ is a formal charge-balancing convention; the physical
  charge transfer may differ from one electron. The step is closed on the
  experimental total, so the energy of the neutral NO₃ radical cancels out of
  every ΔG and of η (it remains only in ``dE_vs_NO3``).
- \*NO₃ → \*NO₂ and \*NO₂ → \*NO are net two-electron deoxygenations. They enter η
  per electron, an average that can hide a harder single transfer (via \*NO₃H,
  \*NO₂H). η is then a lower limit, and the report marks it as one (also for the
  3 e⁻ and 5 e⁻ steps of `co_to_c2h4`).
- N₂ formation is written per nitrogen, \*N → ½ N₂ + \*; the coupling itself is
  2 \*N → N₂ + 2 \*.
- ``no_to_nh3_nhoh`` is a modelled surface-retained variant: in Halder 2026
  hydroxylamine is released and then reduced.
- ``no_to_n2o``: Liu 2019 write the coupling as one step, 2 \*NO → \*N₂O + \*O (r8);
  Wang 2022 (Fig. 2) show a separate dimer, \*N₂O₂, that is protonated next. Model
  choices here: the cis, N-down start, the split of the dimer without protonation,
  and the stop at N₂O.
- The first step of ``no2_to_no`` is a net step, adsorption plus dissociation.
- ``no3_to_n2`` combines steps from several papers; no single source shows the
  complete sequence.

Sources of the implementation
-----------------------------
- J.-X. Liu, D. Richards, N. Singh, B. R. Goldsmith, *ACS Catal.* **9**, 7052–7064 (2019), doi:10.1021/acscatal.9b02179 — Direct mechanism on stepped metals: N–O scission that leaves \*O on the surface, \*O removed as water, N + N association, N₂O from two NO\*; nitrate adsorption with ΔG(U) = ΔG − eU. Used in: no_dissociative, no_to_n2o, no2_to_no, the last step of no3_to_n2, the nitrate adsorption descriptor.
- Y. Wang, A. Xu, Z. Wang et al., *J. Am. Chem. Soc.* **142**, 5702–5708 (2020), doi:10.1021/jacs.9b13347 — Order of the nitrate deoxygenation, not the electron count per step used here; nitrate adsorption limits Cu; 0.69 V vs RHE at pH 14. Its first deoxygenation starts from charged \*NO₃⁻ and takes one electron, the next takes two (SI, p. S6). Here the adsorption releases one electron (neutral \*NO₃, as in Liu 2019, r1) and each net deoxygenation takes two: the count through \*NO₂ agrees, but the step energies are not interchangeable. Used in: no3_to_nh3 and no3_to_n2 up to \*NO, the nitrate adsorption descriptor.
- S. Wang, H. Gao, L. Li et al., *Nano Energy* **100**, 107517 (2022), doi:10.1016/j.nanoen.2022.107517 — N-end route \*NO → \*NOH → \*N → \*NH → \*NH₂ → \*NH₃ → NH₃(g); nitrate adsorption as a screening criterion. Used in: no_to_nh3_noh, the tail of no3_to_nh3, the N–O cut of no3_to_n2, the nitrate adsorption descriptor.
- Z. Yu, M. Gu, Y. Wang, H. Li, Y. Chen, L. Wei, *Adv. Energy Sustain. Res.* **5**, 2300284 (2024), doi:10.1002/aesr.202300284 — Background: review. No step or value here relies on it.
- F.-Y. Chen, Z.-Y. Wu, S. Gupta et al., *Nat. Nanotechnol.* **17**, 759–767 (2022), doi:10.1038/s41565-022-01121-4 — Deoxygenation that leaves O\* on the surface, removed as OH⁻ at pH 14; 0.69 V vs RHE for NO₃⁻/NH₃. Used in: the oxygen handling of the scission routes, the potential of no3_to_nh3.
- A. C. A. de Vooys, M. T. M. Koper, R. A. van Santen, J. A. R. van Veen, *J. Catal.* **202**, 387–394 (2001), doi:10.1006/jcat.2001.3275 — NH₃ forms from adsorbed NO; N₂O is believed to form through a weakly adsorbed NO dimer. Used in: adsorbed \*NO as the first state of no_to_nh3_noh and no_to_nh3_nhoh, the dimer of no_to_n2o.
- M. Duca, M. C. Figueiredo, V. Climent, P. Rodriguez, J. M. Feliu, M. T. M. Koper, *J. Am. Chem. Soc.* **133**, 10928–10939 (2011), doi:10.1021/ja203234v — Background: N₂ from nitrite on Pt(100) through adsorbed NH₂ and NO. This route is not implemented and does not support the N + N association of no_dissociative.
- D. Halder, S. Sen, S. Roy, *Commun. Chem.* **9**, 58 (2026), doi:10.1038/s42004-025-01864-w — Review; N-end route (eqs 13–17) and hydroxylamine route with release of NH₂OH (eqs 18–20), used for the order of the intermediates only; 0.69 V (NH₃) and 1.25 V (N₂) vs RHE. Used in: no_to_nh3_noh, no_to_nh3_nhoh, the potentials of no3_to_nh3 and no3_to_n2.

## CER — chlorine evolution
Dispatch key: `{"CER": "<pathway_name>"}`. CHE referenced to the Cl⁻/Cl₂ couple
(E° ≈ 1.36 V vs SHE at 25 °C, unit chloride activity and standard Cl₂ pressure). Electrochemical steps consume Cl⁻ instead of H⁺
(`protons=0, electrons=-1`).

Pathways implemented
--------------------
- ``'volmer'``           : \* + Cl⁻ → \*Cl + e⁻, then \*Cl + Cl⁻ → Cl₂(g) + \* + e⁻  (name used by the web frontend; Volmer–Heyrovsky, 2 Cl⁻ → Cl₂ + 2 e⁻; RuO₂, IrO₂)
- ``'volmer_heyrovsky'`` : the same mechanism under its older name
- ``'volmer_tafel'``     : \* + Cl⁻ → \*Cl + e⁻, then 2 \*Cl → Cl₂(g) + 2 \*    (Pt, Ru, Pd)
- ``'krishtalik'``       : \*O + Cl⁻ → \*OCl + e⁻, then \*OCl + Cl⁻ → Cl₂(g) + \*O + e⁻  (RuO₂, IrO₂, Co₃O₄; legacy name: Volmer–Heyrovsky-type via \*OCl, not the classical Volmer–Krishtalik mechanism)

As for HER, Tafel (chemical, 2 \*Cl, no electron) and Heyrovsky (one electron) are
different elementary reactions. η = |ΔG_Cl\*| is the limiting-potential result of
Volmer–Heyrovsky; for `volmer_tafel` it is only the activity descriptor.

References
----------
Hansen et al. *Phys. Chem. Chem. Phys.* **12**, 283 (2010).
Exner et al. *Electrocatalysis* **6**, 163 (2015).
Exner et al. *ChemElectroChem* **3**, 1607 (2016).
Karlsson & Cornell *Chem. Rev.* **116**, 2982 (2016).
Lim et al. *Nat. Commun.* **11**, 412 (2020).
Kim et al. *Angew. Chem. Int. Ed.* **64**, e202417293 (2025).

## HER — hydrogen evolution
Dispatch key: `{"HER": "<pathway_name>"}`. Foundational reaction; \*H is the
single intermediate, |ΔG_H\*| ≈ 0 marks the volcano apex.

Pathways implemented
--------------------
- ``'volmer'``           : \* + H⁺ + e⁻ → \*H, then \*H + H⁺ + e⁻ → H₂(g) + \*  (name used by the web frontend; Volmer–Heyrovsky, 2 H⁺ + 2 e⁻ → H₂; MoS₂, Au, Ag, Ni–Mo)
- ``'volmer_heyrovsky'`` : the same mechanism under its older name
- ``'volmer_tafel'``     : \* + H⁺ + e⁻ → \*H, then 2 \*H → H₂(g) + 2 \*    (Pt, Pd, Ir)

Tafel and Heyrovsky are different elementary reactions: Heyrovsky transfers one
electron (ΔG = −ΔG_H\* + eU), Tafel none (ΔG = −2 ΔG_H\* at any potential, without
\*H–\*H interaction). They agree only per \*H and at U = 0 V. η = |ΔG_H\*| is the
limiting-potential result of Volmer–Heyrovsky; `volmer_tafel` returns the same
number, where it is only the activity descriptor.

References
----------
Nørskov et al. *J. Electrochem. Soc.* **152**, J23 (2005).
Greeley et al. *Nat. Mater.* **5**, 909 (2006).
Conway & Tilak *Electrochim. Acta* **47**, 3571 (2002).
Skúlason et al. *J. Phys. Chem. C* **114**, 18182 (2010).

## ORR — oxygen reduction
Dispatch key: `{"ORR": "<pathway_name>"}`. Cathodic counterpart of OER.
For conventional single-site associative four-electron ORR, the approximate
\*OH–\*OOH adsorption free-energy scaling relation (~3.2 eV) implies an
idealized minimum overpotential of ~0.37 V within the CHE model. This scaling
constraint does not directly apply to the dissociative pathway, which bypasses
\*OOH, or to the two-electron H₂O₂ pathway. Catalysts with distinct binding
sites may also deviate from conventional scaling.

Pathways implemented
--------------------
- ``'4e_associative'``  : O₂ → \*O₂ → \*OOH → \*O → \*OH → H₂O          (Pt, Pd, Pt₃Ni)
- ``'4e_dissociative'`` : O₂ → 2 \*O → 2 \*OH → 2 H₂O, both \*O reduced    (Pt(111) at low T)
- ``'2e_to_h2o2'``      : O₂ → \*O₂ → \*OOH → H₂O₂(aq)                  (Au, Hg, Co–N₄, Fe–N₄)

O₂ is derived from water in all three routes (O₂ + 2 H₂ → 2 H₂O, −4.92 eV).
``'2e_to_h2o2'`` is also pinned to O₂ + 2(H⁺ + e⁻) → H₂O₂(aq) = −2 × 0.70 eV,
closing the H₂O₂ release step: the experimental aqueous H₂O₂ replaces the
computed gas molecule. In ``'4e_associative'`` and ``'2e_to_h2o2'``, \*O₂ that is
less stable than O₂(g) is counted as released (release limit, see "Overpotential
calculators").

References
----------
Nørskov et al. *J. Phys. Chem. B* **108**, 17886 (2004).
Stamenkovic et al. *Nat. Mater.* **6**, 241 (2007).
Greeley et al. *Nat. Chem.* **1**, 552 (2009).
Siahrostami et al. *Nat. Mater.* **12**, 1137 (2013).
Kulkarni et al. *Chem. Rev.* **118**, 2302 (2018).

## NRR — nitrogen reduction
Dispatch key: `{"NRR": "<pathway_name>"}`. Electrochemical analog of
Haber–Bosch. Strongly limited by HER competition and by weak \*N₂ binding on
most metals.

N₂ + 6H⁺ + 6e⁻ → 2 NH₃(aq), U_eq = 0.092 V vs RHE (the N₂(g)/NH₃(aq) couple).
The steps are closed on the experimental total, −6 × 0.092 = −0.552 eV; the
difference to the computed total is split equally over the two NH₃ releases
(`pin_species="NH3"`), so both carry the same aqueous reference and the
computed NH₃ energy cancels out. No separate entropy or solvation term is
added; the difference takes up both, together with the model error.

Pathways implemented
--------------------
- ``'distal'``       : \*N₂ → \*NNH → \*NNH₂ → \*N + NH₃ → \*NH → \*NH₂ → \*NH₃ → NH₃         (Ru, Mo, Re, Mo–N₃)
- ``'alternating'``  : \*N₂ → \*NNH → \*NHNH → \*NHNH₂ → \*N₂H₄ → \*NH₂ + NH₃ → \*NH₃ → NH₃   (Fe, Co, Fe–N₄)
- ``'dissociative'`` : N₂ → 2 \*N → 2 \*NH → 2 \*NH₂ → 2 \*NH₃ → 2 NH₃                        (Fe, Ru, Os; favoured by strong \*N binding)

NH₃ release: every pathway forms \*NH₃ first and releases it in a chemical step,
like the NO / NO₃⁻ → NH₃ pathways, so η does not depend on how the release is
written. The first NH₃ of `distal` and `alternating` leaves in the step that
breaks the N–N bond (written as one net step, which does not mean that both happen at the same time). \*NH₃ that is less stable
than released NH₃, or that desorbs during relaxation, is counted as released
(`gas_limit`, also in `no_to_nh3_noh`, `no_to_nh3_nhoh` and `no3_to_nh3`). An
uphill desorption is not part of η; the report names it.

`dissociative` completes and releases one NH₃ before the second N is
hydrogenated; both N atoms use the same single-site energies. This is an
adaptation of Skúlason 2012 (eqs 13–21), where both N atoms go to \*NH, then both
to \*NH₂, then both to \*NH₃ before desorption. With independent-site energies
both orders give the same η.

Not in η: the N₂ scission of `dissociative` (a chemical step, so a low or even
negative η does not mean an active surface; read its ΔG together with η) and the
competition with HER. The scission also depends on its barrier, neighbouring
sites and coverage, and too strong \*N binding can poison the surface. NH₄⁺ is not modelled:
below about pH 9.25 it is the main dissolved form, and at pH 0 the N₂/NH₄⁺
potential is about 0.27 V.

References
----------
Skúlason et al. *Phys. Chem. Chem. Phys.* **14**, 1235 (2012).
Foster et al. *Nat. Catal.* **1**, 490 (2018).
Montoya et al. *ChemSusChem* **8**, 2180 (2015).
Singh et al. *ACS Catal.* **7**, 706 (2017).
Andersen et al. *Nature* **570**, 504 (2019).
Suryanto et al. *Nat. Catal.* **2**, 290 (2019).

---

# Planned / candidate reactions

The following all fit the same `ReactionPathway` / `_create_adsorbate_with_dummy`
template and would be drop-in additions. Effort estimates are relative to the
HER block (smallest existing reaction; ~100 lines).

## HOR — hydrogen oxidation
Reverse of HER (Volmer + Heyrovsky/Tafel run backwards). Effort: tiny; just
reversed pathways, no new geometry. Useful for fuel-cell anode work.

References
----------
Sheng et al. *J. Electrochem. Soc.* **157**, B1529 (2010).
Strmcnik et al. *Nat. Chem.* **5**, 300 (2013).
Durst et al. *Energy Environ. Sci.* **7**, 2255 (2014).

## AOR — ammonia oxidation
2 NH₃ + 6 OH⁻ → N₂ + 6 H₂O + 6 e⁻. Dehydrogenation cascade
\*NH₃ → \*NH₂ → \*NH → \*N → N₂; reuses every intermediate already in NOXRR.
Effort: tiny. Important for direct-ammonia fuel cells.

References
----------
Vidal-Iglesias et al. *J. Catal.* **233**, 237 (2005).
Bunce & Bejan *Electrochim. Acta* **56**, 8085 (2011).
Boggs & Botte *J. Power Sources* **192**, 573 (2009).
Rosca et al. *Chem. Rev.* **109**, 2209 (2009).

## MOR — methanol oxidation
CH₃OH + H₂O → CO₂ + 6 H⁺ + 6 e⁻. Dehydrogenation through \*CH₃OH → \*CH₂OH →
\*CHOH → \*CO → CO₂, with the well-known \*CO poisoning detour. Reuses CO,
CHO, CHOH, CH₂O, CH₂OH from CO2RR. Effort: small. New ref: gas-phase CH₃OH
already present.

References
----------
Hamnett *Catal. Today* **38**, 445 (1997).
Yu et al. *J. Phys. Chem. C* **116**, 10906 (2012).
Cao et al. *Chem. Soc. Rev.* **35**, 1230 (2006).
Wasmus & Küver *J. Electroanal. Chem.* **461**, 14 (1999).

## FAOR — formic acid oxidation
HCOOH → CO₂ + 2 H⁺ + 2 e⁻. Direct (\*HCOO → CO₂) vs indirect (\*COOH → \*CO
poison → CO₂) bifurcation. Reuses OCHO/COOH/CO from CO2RR. Effort: small.
New ref: HCOOH crystal (look up MP).

References
----------
Capon & Parsons *J. Electroanal. Chem.* **44**, 1 (1973) — original dual-path.
Cuesta et al. *Phys. Chem. Chem. Phys.* **13**, 20091 (2011).
Yu & Pickup *J. Power Sources* **182**, 124 (2008).
Chen et al. *Angew. Chem. Int. Ed.* **45**, 981 (2006).

## BER — bromine evolution
2 Br⁻ → Br₂ + 2 e⁻. Direct analog of CER with Br substituted for Cl.
Volmer–Tafel, Volmer–Heyrovsky, and Krishtalik (\*OBr) pathways. Effort: small
(copy of CER). New refs: \*Br, \*OBr adsorbates and Br₂ crystal.

References
----------
Vos & Koper *J. Electroanal. Chem.* **819**, 260 (2018).
Karlsson & Cornell *Chem. Rev.* **116**, 2982 (2016).
Tomashov & Strukov *Russ. J. Phys. Chem.* **35**, 1112 (1961) — original kinetics.

## UOR — urea oxidation
CO(NH₂)₂ + 6 OH⁻ → N₂ + CO₂ + 5 H₂O + 6 e⁻. Direct vs Ni(III)-mediated
(indirect) mechanism. Effort: medium-large. Adds urea-specific intermediate
geometries (\*urea, \*NH₂CO, \*NHCO, …) and a urea gas-phase reference.
Practical relevance: wastewater + H₂ co-generation.

References
----------
Boggs et al. *Chem. Commun.* 4859 (2009).
Wang et al. *J. Mater. Chem. A* **5**, 3208 (2017).
Yan et al. *Appl. Catal. B* **122–123**, 73 (2012).
Vedharathinam & Botte *Electrochim. Acta* **108**, 660 (2013).

## EOR — ethanol oxidation
C₂H₅OH → CO₂ (full oxidation) or CH₃COOH (partial). C₁ vs C₂ branching with
C–C bond cleavage as the central question. Effort: large; the mechanism is
genuinely unsettled and the intermediate library is extensive (\*CH₃CH₂OH,
\*CH₃CHO, \*CH₃COO, \*CHCO, …).

References
----------
Lai et al. *ACS Catal.* **2**, 1042 (2012).
Bayer et al. *Appl. Catal. B* **138–139**, 313 (2013).
Ferrin & Mavrikakis *J. Am. Chem. Soc.* **131**, 14381 (2009).
Wang et al. *J. Phys. Chem. C* **116**, 6675 (2012).

## Photo-driven variants
Photocatalytic water splitting (HER + OER on a semiconductor), CO₂
photoreduction, N₂ photofixation. The pathway machinery is identical to the
electrochemical counterparts; the photo aspect enters as a thermodynamic gate
(semiconductor band edges vs intermediate energies) and belongs in the
analysis layer downstream of `adsorbates.py`. Likely no new code in
`adsorbates.py` — just a flag downstream.

References
----------
Walter et al. *Chem. Rev.* **110**, 6446 (2010).
Fujishima & Honda *Nature* **238**, 37 (1972).
White et al. *Chem. Rev.* **115**, 12888 (2015) — CO₂ photoreduction.
Comer et al. *Joule* **3**, 1578 (2019) — N₂ photofixation.

---

# Overpotential calculators

One module per reaction under `workchains/`. Each implements the CHE
model with the same return shape:

```python
overpotential, dg_steps, dg_cumulative = calculate_<rxn>_overpotential(
    adsorption_energies, pathway_name)
```

where `adsorption_energies` holds the total energies of the clean slab (`*`), of
the slab with each adsorbate (`*X`) and of the gas references (`H2`, `H2O`, ...),
and `pathway_name` matches the pathway keys in this document.

| Reaction | Module                  | Pathway keys                                       |
|----------|-------------------------|----------------------------------------------------|
| OER      | `workchains/oer.py`     | (4e- mechanism, fixed)                             |
| CO2RR    | `workchains/co2rr.py`   | `co2_to_co`, `co2_to_hcooh`, `co_to_ch4`, `co_to_ch3oh`, `co_to_c2h4`, `co2_to_ch4`, `co2_to_ch3oh` |
| NOXRR    | `workchains/noxrr.py`   | `no_dissociative`, `no_to_nh3_noh`, `no_to_nh3_nhoh`, `no_to_n2o`, `no2_to_no`, `no3_to_nh3`, `no3_to_n2` |
| CER      | `workchains/cer.py`     | `volmer`, `volmer_tafel`, `volmer_heyrovsky`, `krishtalik` |
| HER      | `workchains/her.py`     | `volmer`, `volmer_tafel`, `volmer_heyrovsky`       |
| ORR      | `workchains/orr.py`     | `4e_associative`, `4e_dissociative`, `2e_to_h2o2`  |
| NRR      | `workchains/nrr.py`     | `distal`, `alternating`, `dissociative`            |

**ZPE corrections** are loaded once at module import via
`load_zpe(reaction)` from `workchains/zpe_corrections.yaml`. That file
covers every adsorbate and gas-phase species touched by these pathways;
see the file header for the convention (full harmonic ZPE per species,
not a delta against ZPE-folded references).

**Gas-phase references** are computed with the same model as the surfaces, from
the cells in `codes/files/molecular_references/`, and arrive inside
`adsorption_energies` as energies per molecule. Only those a pathway needs are
computed, for example `Cl2` for CER and `H2O2` for `2e_to_h2o2`.

The CER `equilibrium_potential = 1.36` is vs SHE (the Cl⁻/Cl₂ couple),
not vs RHE — downstream code reading this value should account for the
reference difference.

The pathway dicts in the per-reaction modules use the same stoichiometric
convention as `co2rr.py` (positive = product, negative = reactant). A consumed
(H⁺ + e⁻) is written as `H2: -1/2`, a released one as `H2: +1/2`. In CER, a
consumed Cl⁻ is written as `Cl2: -1/2`; the step that also releases Cl₂ then has
−1/2 + 1 = `Cl2: +1/2`.

**Release limit** (`gas_limit` in the pathway dicts). An adsorbed molecule that a
chemical step exchanges with its released form is taken at the lower of the two:
G_eff(\*X) = min[G(\*X), G(\*) + G(X)]. The chemical step then has ΔG = 0 and the
neighbouring electrochemical step starts from, or ends at, the released species.
The same holds if \*X desorbs during relaxation and no bound structure is found.
It applies to \*CO in `co2_to_co`, \*O₂ in `4e_associative` and `2e_to_h2o2`, and
\*NH₃ in the three NRR pathways, `no_to_nh3_noh`, `no_to_nh3_nhoh` and
`no3_to_nh3`. It is a convention of the calculation; it does not show that the
bound state never forms. The report shows "counted as released" under η.

Every step also states its electron and proton counts explicitly,
`'e-': n_e, 'H+': n_H` (no energy). A step with `n_e = 0` is a **chemical
step** (adsorption, bond scission, coupling, desorption): the electrode
potential does not change it. The overpotential comes from the
electrochemical steps only, each divided by its electron count
(`utils.che_step_analysis`):

- reduction: `U_L = min_i(-ΔG_i / n_i)`, `η = U_eq - U_L`
- oxidation: `U_L = max_i(ΔG_i / n_i)`, `η = U_L - U_eq`

With one electron per step this is the familiar `max ΔG_i`. Chemical steps
never set η, but an uphill one can stall the cycle at any potential. A step
with `n_e < 0` is a **counter-current step**: it releases an electron in a
reduction (the nitrate adsorption NO₃⁻ + \* → \*NO₃ + e⁻), so driving the
reduction harder makes it more uphill, and it is not part of η either. If it is
still uphill at `U_L`, no potential makes all steps downhill, however low η is
(`counter_uphill_at_U_L`). The report names both kinds of uphill step next to η
and marks η as a "Restricted score: no potential makes all steps downhill in this model";
a chemical step is highlighted above 0.75 eV, a guide value (a barrier of that
height gives about one event per second at 300 K, and a barrier is at least as
high as ΔG). Each stored row reports them under `attributes["descriptors"]["steps"]`
(`pds`, `U_L`, `n_e`, `dG_per_e`, `chemical_steps`, `max_chemical_dG`,
`max_chemical_step`, `counter_steps`, `counter_dG_at_U_L`,
`max_counter_dG_at_U_L`, `max_counter_step`, `counter_uphill_at_U_L`). For CO2RR, NOXRR, ORR and NRR the signed `'e-'` counts must add
up to `n_electrons`, which is checked (a cycle that does not close is
refused); the same check runs for HER and CER. Their `volmer` pathway is
Volmer–Heyrovsky, one electron per step, so η = `|ΔG_H*|` / `|ΔG_Cl*|`.
`volmer_tafel` is evaluated with the same steps, as a descriptor.

---

# Nano particles
Dispatch key: `'nano_particles': False / True`.

The key has to be present or the frontend update will fail. With `True`, the
catalysis WorkChain is bypassed entirely and nano-particle generation runs
instead. More documentation will follow.
