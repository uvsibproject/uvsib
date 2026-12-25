from collections import Counter
from datetime import datetime, timezone
from ase.io import jsonio
from aiida.engine import WorkChain, if_
from aiida.plugins import WorkflowFactory
from aiida.orm import Str, List, Dict
from uvsib.db.tables import DBSurface
from uvsib.db.utils import add_surface_ml_adsorbate, update_json_path_by_id
from uvsib.db.utils import query_by_columns
from uvsib.workchains.utils import (get_code, get_model_device, che_pathway, che_step_analysis,
                                    che_gas_limit, gas_limit_used)
from uvsib.workchains.oer import calculate_oer_overpotential
from uvsib.workchains.co2rr import calculate_co2rr_overpotential
from uvsib.workchains.noxrr import calculate_noxrr_overpotential, noxrr_descriptors
from uvsib.workchains.cer import calculate_cer_overpotential
from uvsib.workchains.her import calculate_her_overpotential
from uvsib.workchains.nrr import calculate_nrr_overpotential
from uvsib.workchains.orr import calculate_orr_overpotential
from uvsib.workchains.ladder import (LADDER_MOST_STABLE, LADDER_SINGLE_SITE, LATTICE_O_CUTOFF,
                                     lattice_oxygen_flags, most_stable_sets)
from uvsib.workchains.slab_symmetry import surface_symmetric, prefer_symmetric
from uvsib.workflows import settings

MAX_NUM_ADS = settings.MAX_NUM_ADS


def _reason_key(rec):
    """(adsorbate, reason) of one rejected.json record, with the numbers
    stripped from the reason so equal failures group together."""
    reason = str(rec.get("reason") or "unknown")
    ads = rec.get("adsorbate")
    if reason.startswith("energy outlier for "):
        ads = ads or reason[len("energy outlier for "):].split(":")[0]
        reason = "energy outlier"
    reason = reason.split(" (max displacement")[0]
    return ads or "?", reason


def rejected_counts(rejected):
    """rejected.json records -> [{"adsorbate", "reason", "count"}, ...], most frequent first."""
    counts = Counter(_reason_key(rec) for rec in rejected)
    return [{"adsorbate": ads, "reason": reason, "count": n}
            for (ads, reason), n in counts.most_common()]

# reaction -> (overpotential calculator, eta storage threshold in V); shared
# with AdsorptionUncertaintyWorkChain so committee models go through exactly
# the same CHE bookkeeping
REACTION_FUNCTIONS = {
    "OER": (calculate_oer_overpotential, 2.0),
    "CO2RR": (calculate_co2rr_overpotential, 2.0),
    "CER": (calculate_cer_overpotential, 2.0),
    "NRR": (calculate_nrr_overpotential, 2.0),
    "NOXRR": (calculate_noxrr_overpotential, 2.0),
    "HER": (calculate_her_overpotential, 2.0),
    "ORR": (calculate_orr_overpotential, 2.0)
}

# reaction -> function(energy_set, reaction_path, eta, dG_steps) returning extra
# per-site descriptors, stored under attributes["descriptors"] of the row.
# Descriptors are reported next to eta and never enter it (e.g. the nitrate
# adsorption free energy, which runs against the reduction steps with potential).
REACTION_DESCRIPTORS = {
    "NOXRR": noxrr_descriptors,
}

def get_structure_uuid_surface_id(chemical_formula):
    """
    Return (structure_uuid, surface_id) tuples for all DBSurface entries 
    with the given composition
    """
    rows = query_by_columns(DBSurface, {"composition": chemical_formula})
    return [(row.structure_uuid, row.id) for row in rows]

class AdsorbatesWorkChain(WorkChain):
    """Adsorbates WorkChain"""
    @classmethod
    def define(cls, spec):
        super().define(spec)
        spec.input("chemical_formula", valid_type=Str)
        spec.input("reaction", valid_type=Str)
        spec.input("reaction_path", valid_type=Str)

        spec.outline(
            cls.setup,
            cls.run_adsorbs,
            cls.inspect_adsorbs,
            cls.store_results_ml,
            if_(cls.should_run_uncertainty)(
                cls.run_uncertainty,
                cls.inspect_uncertainty
            ),
            cls.final_report
        )

        spec.exit_code(300,"ERROR_CALCULATION_FAILED", message="The calculation did not finish successfully")
        spec.exit_code(301,"ERROR_NO_SURFACE_FOUND", message="No stable surface was found for the given formula.")
        spec.exit_code(302,"NO_CANDIDATES_WITHIN_ETA_LIMIT", message="No candidates we within the given eta limit")

    def setup(self):
        """Setup and report"""
        self.ctx.chemical_formula = self.inputs.chemical_formula.value
        self.ctx.reaction = self.inputs.reaction.value
        self.ctx.reaction_path = self.inputs.reaction_path.value
        self.ctx.structure_surface_rows = get_structure_uuid_surface_id(self.ctx.chemical_formula)
        self.ctx.selected_surfaces = []
        self.ctx.ml_results = {}
        self.ctx.candidates = 0
        self.ctx.relaxation_results = {}
        self.ctx.adsorption_sets = {}
        self.report(f"Running Adsorbates WorkChain for {self.ctx.chemical_formula}. "
                    f"Reaction: {self.ctx.reaction}, reaction_path: {self.ctx.reaction_path}")
        if not self.ctx.structure_surface_rows:
            self.report(f"ERROR: no stable surface was found for {self.ctx.chemical_formula}")
            return self.exit_codes.ERROR_NO_SURFACE_FOUND

    def run_adsorbs(self):
        """Run Adsorbates WorkChain: up to MAX_NUM_ADS most stable surfaces per bulk uuid."""
        by_uuid = {}
        for structure_uuid, surface_id in self.ctx.structure_surface_rows:
            slab_row = query_by_columns(DBSurface, {"id": surface_id})[0]
            sfe = slab_row.formation_energy if slab_row.formation_energy is not None else float("inf")
            by_uuid.setdefault(str(structure_uuid), []).append((sfe, slab_row, surface_id))

        self.ctx.not_screened = []
        self.ctx.unequal_sides = []
        for uid, rows in by_uuid.items():
            rows.sort(key=lambda x: x[0])
            # slabs whose two sides differ are screened only when the bulk has
            # no symmetric slab (workchains/slab_symmetry.py); the flag is
            # computed for rows stored before it existed
            flags = {fid: surface_symmetric(row) for _, row, fid in rows}
            considered, dropped = prefer_symmetric(rows, lambda x: flags[x[2]], MAX_NUM_ADS)
            for _, _, fid in dropped:
                (self.ctx.unequal_sides if flags[fid] is False and any(flags[f] is not False for f in flags)
                 else self.ctx.not_screened).append((uid, str(fid)))
            n_asym = sum(v is False for v in flags.values())
            self.report(f"uuid={uid}: {len(considered)} surface(s) considered "
                        f"(of {len(rows)} available; {n_asym} with unequal sides"
                        + (", none symmetric: screened anyway)" if n_asym == len(rows) else ")"))
            for sfe, row, fid in considered:
                self.ctx.selected_surfaces.append((f"{uid}", f"{fid}"))
                builder = self._construct_adsorbate_builder(row.slab, self.ctx.reaction, self.ctx.reaction_path)
                future = self.submit(builder)
                self.to_context(**{f"{uid}_{fid}": future})

    def inspect_adsorbs(self):
        """Inspect Adsorbates WorkChain and start the per-surface diagnostics"""
        failed = []
        # surface_id -> what happened to its adsorption sets; completed in
        # store_results_ml and saved to DBSurface.attributes for the pipeline report
        self.ctx.diagnostics = {fid: {"bulk_uuid": uid, "job": "not_screened", "max_num_ads": MAX_NUM_ADS}
                                for uid, fid in self.ctx.get("not_screened", [])}
        self.ctx.diagnostics.update({fid: {"bulk_uuid": uid, "job": "unequal_sides"}
                                     for uid, fid in self.ctx.get("unequal_sides", [])})
        for uid, fid in self.ctx.selected_surfaces:
            ads_wch = self.ctx[f"{uid}_{fid}"]
            if not ads_wch.is_finished_ok:
                failed.append(f"{uid}_{fid} (exit status: {ads_wch.exit_status})")
                self.ctx.diagnostics[fid] = {"bulk_uuid": uid, "job": "failed",
                                             "exit_status": ads_wch.exit_status}
                continue

            output_dict = ads_wch.outputs.output_dict
            out = output_dict.get_dict()
            # complete sets, plus (jobs from the partial-set version on) the
            # valid adsorbates of incomplete sets and their references, for
            # the most-stable-site ladder in store_results_ml
            self.ctx.ml_results[f"{str(uid)}_{fid}"] = {
                key: out.get(key) or [] for key in ("structures", "partial", "clean_slabs", "gas_refs")}
            self.ctx.diagnostics[fid] = {
                "bulk_uuid": uid,
                "job": "ok",
                "summary": out.get("summary"),   # None for jobs run before the summary existed
                "rejected": rejected_counts(out.get("rejected") or []),
                "n_missing_intermediate": 0,
                "missing_intermediates": {},
                "n_eta_above": 0,
                "min_eta": None,
                "n_stored": 0,
                # most-stable-site ladder (one per supercell repeat)
                "n_ladder": 0,
                "n_ladder_missing": 0,
                "ladder_missing": {},
                "ladder_min_eta": None,
                "n_ladder_stored": 0,
                "n_lattice_o": {},
            }

        if len(failed) == len(self.ctx.selected_surfaces):
            self.report("ERROR: all sub-workflows failed - no results to process.")
            self._save_diagnostics()
            return self.exit_codes.ERROR_CALCULATION_FAILED
        if failed:
            self.report(f"WARNING: {len(failed)} sub-workflow(s) failed.")

    def _save_diagnostics(self):
        """Report the per-surface diagnostics and store them under
        DBSurface.attributes["adsorbates"][reaction][reaction_path]. Advisory:
        a failed write only warns."""
        from uvsib.workchains.pipeline_report import adsorbate_diagnostic_parts

        ctime = datetime.now(timezone.utc).isoformat()
        path = ["adsorbates", self.ctx.reaction, self.ctx.reaction_path]
        for fid, diag in self.ctx.diagnostics.items():
            diag = dict(diag, ctime=ctime)
            if diag["job"] not in ("not_screened", "unequal_sides"):
                self.report(f"uuid={diag['bulk_uuid']}, surface {fid}: "
                            + "; ".join(adsorbate_diagnostic_parts(diag)))
            try:
                update_json_path_by_id(DBSurface, int(fid), "attributes", path, diag)
            except Exception as exc:
                self.report(f"WARNING: could not store adsorbate diagnostics for surface {fid}: {exc}")

    def store_results_ml(self):
        """Store ML results: one row per complete adsorption site (single-site
        candidates, as before) and one row per supercell repeat of each
        surface built from the most stable valid configuration of every
        intermediate (most-stable-site ladder, ``attributes["ladder"]``)."""
        reaction_map = REACTION_FUNCTIONS

        if self.ctx.reaction not in reaction_map:
            self.report(f"The reaction {self.ctx.reaction} is not known")
            return self.exit_codes.ERROR_CALCULATION_FAILED

        calc_method, eta_threshold = reaction_map[self.ctx.reaction]
        energy_key = '{}_energy'.format(str(settings.inputs['adsorbates']['model']).lower())
        slab_cache = {}
        for parent_key, result in self.ctx.ml_results.items():
            uuid_str, surface_id = parent_key.split("_")
            if surface_id not in slab_cache:
                slab_cache[surface_id] = query_by_columns(DBSurface, {"id": surface_id})[0]
            slab_row = slab_cache[surface_id]
            miller_index = slab_row.slab["miller_index"]
            diag = self.ctx.diagnostics[surface_id]
            store = dict(uuid_str=uuid_str, surface_id=surface_id, miller_index=miller_index)

            # -- single-site candidates (unchanged, plus the lattice-O flags) --
            for adsorb_set in result["structures"]:
                site_type = adsorb_set["site_type"]
                energy_set = {}
                for ads_json in adsorb_set["structures"]:
                    adsorbed = jsonio.decode(ads_json)
                    energy_set[adsorbed.info["adsorbate"]] = adsorbed.info[energy_key]

                try:
                    eta, dG_steps, dG_cumulative = calc_method(energy_set, self.ctx.reaction_path)
                except KeyError as missing:
                    name = str(missing.args[0])
                    diag["n_missing_intermediate"] += 1
                    diag["missing_intermediates"][name] = diag["missing_intermediates"].get(name, 0) + 1
                    # A pathway intermediate is absent from the relaxed set -- e.g.
                    # a fragile dimer like *N2O2 that dissociated during relaxation
                    # and was dropped by the adsorbate validator. Skip THIS
                    # candidate instead of crashing the whole workchain; other
                    # sites/surfaces (and other pathways) are unaffected.
                    self.report(
                        f"Skipping {self.ctx.reaction}/{self.ctx.reaction_path} on "
                        f"surface {surface_id} ({site_type}): missing intermediate "
                        f"{missing.args[0]} in the relaxed set "
                        f"(have: {sorted(energy_set)}).")
                    continue

                if diag["min_eta"] is None or eta < diag["min_eta"]:
                    diag["min_eta"] = float(eta)
                if eta > eta_threshold:
                    diag["n_eta_above"] += 1
                    continue

                diag["n_stored"] += 1
                attributes = {"ladder": LADDER_SINGLE_SITE}
                # intermediates whose O is bonded to a lattice O (peroxo on
                # oxides): reported, but the single-site eta is kept as is
                flags = lattice_oxygen_flags(adsorb_set["structures"])
                if flags:
                    attributes["lattice_o"] = flags
                # adsorbates at the gas level: desorbed, or bound above the gas
                at_gas = gas_limit_used(self.ctx.reaction, self.ctx.reaction_path, energy_set, dG_steps)
                if at_gas:
                    attributes["gas_limit"] = at_gas
                self._store_row(store, energy_set, adsorb_set, eta, dG_steps, dG_cumulative, attributes)

            # -- most-stable-site ladder, one per supercell repeat --
            ladders = most_stable_sets(result["structures"], energy_key,
                                       partial_sets=result.get("partial"),
                                       clean_slabs=result.get("clean_slabs"),
                                       gas_refs=result.get("gas_refs"))
            for ladder in ladders:
                diag["n_ladder"] += 1
                for name, n in ladder["n_lattice_o"].items():
                    diag["n_lattice_o"][name] = diag["n_lattice_o"].get(name, 0) + n
                energy_set = ladder["energies"]
                try:
                    # a gas-limit species without a valid structure takes the
                    # gas level only where it was seen to desorb
                    for name in che_gas_limit(self.ctx.reaction, self.ctx.reaction_path):
                        if name not in energy_set and not ladder["desorbed"].get(name):
                            raise KeyError(name)
                    eta, dG_steps, dG_cumulative = calc_method(dict(energy_set), self.ctx.reaction_path)
                except KeyError as missing:
                    name = str(missing.args[0])
                    diag["n_ladder_missing"] += 1
                    diag["ladder_missing"][name] = diag["ladder_missing"].get(name, 0) + 1
                    self.report(
                        f"No most-stable ladder for {self.ctx.reaction}/{self.ctx.reaction_path} on "
                        f"surface {surface_id}, repeat {ladder['repeat']}: no valid {name} "
                        f"(have: {sorted(energy_set)}).")
                    continue
                if diag["ladder_min_eta"] is None or eta < diag["ladder_min_eta"]:
                    diag["ladder_min_eta"] = float(eta)
                if eta > eta_threshold:
                    continue
                diag["n_ladder_stored"] += 1
                adsorb_set = {key: ladder[key] for key in ("site_type", "ads_coord", "repeat", "structures")}
                attributes = {
                    "ladder": LADDER_MOST_STABLE,
                    "sources": ladder["sources"],
                    "n_valid": ladder["n_valid"],
                    "n_lattice_o": ladder["n_lattice_o"],
                    "lattice_o_cutoff": LATTICE_O_CUTOFF,
                }
                at_gas = gas_limit_used(self.ctx.reaction, self.ctx.reaction_path, energy_set, dG_steps)
                if at_gas:
                    attributes["gas_limit"] = at_gas
                    attributes["sources"] = dict(ladder["sources"])
                    for name in at_gas:
                        if name not in energy_set:   # desorbed everywhere: no structure
                            attributes["sources"][name] = {"site_type": "gas", "ads_coord": None,
                                                           "energy": None, "from": "gas"}
                    attributes["desorbed"] = ladder["desorbed"]
                self._store_row(store, energy_set, adsorb_set, eta, dG_steps, dG_cumulative, attributes)

        for diag in self.ctx.diagnostics.values():
            if diag["job"] == "ok":
                diag["eta_limit"] = float(eta_threshold)
        self._save_diagnostics()

    def _store_row(self, store, energy_set, adsorb_set, eta, dG_steps, dG_cumulative, attributes):
        """One DBSurfaceMLAdsorbate row (single site or most-stable ladder)."""
        self.ctx.candidates += 1
        describe = REACTION_DESCRIPTORS.get(self.ctx.reaction)
        descriptors = describe(energy_set, self.ctx.reaction_path, eta, dG_steps) if describe else {}
        # which step sets eta (per electron) and the largest chemical step,
        # which never enters eta but can stall the cycle (utils.che_step_analysis)
        pathway = che_pathway(self.ctx.reaction, self.ctx.reaction_path)
        if pathway is not None:
            descriptors = dict(descriptors, steps=che_step_analysis(pathway[0], dG_steps, pathway[1]))
        if descriptors:
            attributes = dict(attributes, descriptors=descriptors)
        add_surface_ml_adsorbate(existing_uuid=store["uuid_str"], surf_id=store["surface_id"],
                                 surface_miller_index=store["miller_index"],
                                 comp=self.ctx.chemical_formula,
                                 react=self.ctx.reaction, react_path=self.ctx.reaction_path,
                                 site_type=adsorb_set["site_type"], ads_coord=adsorb_set["ads_coord"],
                                 repeat=adsorb_set["repeat"],
                                 e=eta, dG_steps=dG_steps, dG_cumulative=dG_cumulative,
                                 ad_set=adsorb_set, attributes=attributes)

    def should_run_uncertainty(self):
        """Committee eta uncertainty (AdsorptionUncertaintyWorkChain). Opt-in via
        ``settings.ADSORPTION_UNCERTAINTY_ENABLED``; needs stored candidates."""
        return settings.ADSORPTION_UNCERTAINTY_ENABLED and self.ctx.candidates > 0

    def run_uncertainty(self):
        """Submit AdsorptionUncertaintyWorkChain for the stored candidates."""
        Workflow = WorkflowFactory("adsorptionuncertainty")
        builder = Workflow.get_builder()
        builder.chemical_formula = Str(self.ctx.chemical_formula)
        builder.reaction = Str(self.ctx.reaction)
        builder.reaction_path = Str(self.ctx.reaction_path)
        self.to_context(**{"uncertainty": self.submit(builder)})

    def inspect_uncertainty(self):
        """Advisory stage: never fail the adsorbates workchain on the uncertainty analysis."""
        wch = self.ctx.uncertainty
        if not wch.is_finished_ok:
            self.report(f"AdsorptionUncertaintyWorkChain did not finish OK (exit {wch.exit_status}); "
                        "continuing without eta uncertainty.")
            return
        self.report("AdsorptionUncertaintyWorkChain finished; uncertainty written for the stored candidates.")

    def final_report(self):
        """Final report"""
        if self.ctx.candidates == 0:
            self.report(f"AdsorbatesWorkChain for {self.ctx.chemical_formula}: no candidates below eta threshold.")
            return self.exit_codes.NO_CANDIDATES_WITHIN_ETA_LIMIT
        self.report(f"{self.ctx.reaction} WorkChain for {self.ctx.chemical_formula}: "
                    f"{self.ctx.candidates} eta for {self.ctx.reaction_path}.")

    def _construct_adsorbate_builder(self, slab, reaction, pathway):
        ML_model = settings.inputs['adsorbates']['model']
        structure = [slab]
        slab_energy = slab["energy"]
        Workflow = WorkflowFactory(ML_model.lower())
        builder = Workflow.get_builder()
        builder.input_structures = List(structure)
        if self.ctx.reaction == "OER":
            builder.local_label = Str("Adsorbates: OER on {}".format(self.ctx.chemical_formula))
        else:
            builder.local_label = Str("Adsorbates: {} on {}".format(self.ctx.reaction_path, self.ctx.chemical_formula))
        builder.code = get_code(ML_model)

        model, model_path, device = get_model_device(ML_model)
        relax_key = "adsorbates"
        job_info = {
            "job_type": "adsorbates",
            "ML_model": ML_model,
            "model_name": model,
            "model_path": model_path,
            "model_head": settings.inputs['adsorbates']['head'],
            "device": device,
            "slab_energy": slab_energy,
            "fmax": settings.inputs[relax_key]["fmax"],
            "max_steps": settings.inputs[relax_key]["max_steps"],
            "reaction": reaction,
            "pathway": pathway
        }
        # post-relaxation sanity checks, see docs/sanity_checks.md
        cfg = settings.inputs[relax_key]
        job_info.update({
            "validate": bool(cfg.get("validate", False)),
            "check_slab_integrity": bool(cfg.get("check_slab_integrity", False)),
            "check_energy_outliers": bool(cfg.get("check_energy_outliers", False)),
            "bind_tol": cfg.get("bind_tol"),
            "graph_tol": cfg.get("graph_tol"),
            "slab_max_disp": cfg.get("slab_max_disp"),
            "energy_mad_factor": cfg.get("energy_mad_factor"),
            # several starting azimuths per site: OER *OH/*OOH, ORR *OOH, CO2RR *COOH
            "multi_azimuth": bool(cfg.get("multi_azimuth", False)),
        })

        builder.job_info = Dict(job_info)
        return builder
