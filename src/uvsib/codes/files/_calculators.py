"""ASE calculator factory used by relax / face_build / adsorbates / mh.

Shipped as a sidecar alongside each ``aiida.py`` script (see the CalcJob
``prepare_for_submission`` of mace / mattersim / upet / uma / sevennet / grace /
minimahopping). Each script does ``from _calculators import make_calculator``
and the workchain controls the backend + UMA task head via ``--ML_model`` and
``--task_name``.
"""

import os

_UMA_TASKS = ("omat", "oc20", "oc22", "omol", "odac", "omc")
# "default" is the only head of the single-head checkpoints (e.g. MACE-MATPES-PBE-0);
# the others belong to MACE-MH-1. MACE only warns about a head that the checkpoint
# does not have and uses another one, so keep head and model file in step.
_MACE_TASKS = ("default", "omat_pbe", "omol", "spice_wB97M", "rgd1_b3lyp", "oc20_usemppbe", "matpes_r2scan")

# SevenNet (https://github.com/MDIL-SNU/SevenNet) pretrained keywords understood
# by ``sevenn.calculator.SevenNetCalculator``. A local checkpoint path passed via
# ``--model_path`` overrides these; the list is informational only (SevenNet
# accepts other keywords / released checkpoints too, so it is not enforced).
_SEVENNET_MODELS = ("7net-0", "7net-l3i5", "7net-mf-ompa", "7net-omat", "7net-omni", "7net-nano-5.5")
# ``modal`` values for the multi-fidelity SevenNet checkpoints (7net-mf-ompa /
# 7net-omni); ignored by the single-fidelity ones. Passed through from
# ``--task_name`` when set to a real value.
_SEVENNET_MODALS = ("mpa", "omat24")

# GRACE (https://github.com/ICAMS/grace-tensorpotential) foundation-model
# aliases accepted by ``tensorpotential.calculator.grace_fm``. A local
# TensorFlow SavedModel directory passed via ``--model_path`` overrides these
# (loaded through ``TPCalculator``); the list is informational only -- GRACE
# ships more aliases and pulls the weights from HuggingFace on first use.
_GRACE_MODELS = (
    "GRACE-1L-OMAT", "GRACE-2L-OMAT", "GRACE-3L-OMAT-large",
    "GRACE-1L-OAM", "GRACE-2L-OAM",
    "GRACE-2L-SMAX-OMAT-M", "GRACE-2L-SMAX-OMAT-L",
)

def make_calculator(ml_model, *, model=None, model_path=None, device="cuda",
                    task_name=None):
    """Build an ASE calculator from the workflow-supplied backend identifier.

    Parameters
    ----------
    ml_model : str
        Backend tag passed in via ``--ML_model``. Recognised tokens (substring
        match, matching the workchain dispatch):
        ``MACE``, ``uPET``, ``MatterSim``, ``UMA``, ``SevenNet``, ``GRACE``.
    model : str | None
        HuggingFace-style model name / pretrained keyword (``--model``); used by
        uPET, UMA, SevenNet (e.g. ``7net-0``, ``7net-mf-ompa``) and GRACE
        (e.g. ``GRACE-2L-OMAT``, ``GRACE-2L-OAM``).
    model_path : str | None
        Local path to a checkpoint (``--model_path``); used by MACE, MatterSim
        and SevenNet. For SevenNet an existing path takes precedence over the
        ``model`` keyword; for GRACE an existing path is loaded as a TensorFlow
        SavedModel directory via ``TPCalculator``.
    device : str
        Torch device string. GRACE (TensorFlow) has no device argument -- a
        ``cpu`` value only hides the GPUs via ``CUDA_VISIBLE_DEVICES``.
    task_name : str | None
        UMA task head (must be one of ``{_UMA_TASKS}``), or the SevenNet
        ``modal`` selector for multi-fidelity checkpoints (e.g. ``mpa``,
        ``omat24``). Ignored for the other backends and when unset / ``"None"``.
    """
    if "MACE" in ml_model:
        if task_name not in _MACE_TASKS:
            raise ValueError(f"Unknown MACE task_name '{task_name}'. Expected one of: {', '.join(_MACE_TASKS)}.")
        from mace.calculators import mace_mp
        return mace_mp(model=model_path, default_dtype="float64", device=device, head=task_name)

    if "uPET" in ml_model:
        from upet.calculator import UPETCalculator
        return UPETCalculator(model=model, device=device)

    if "MatterSim" in ml_model:
        from mattersim.forcefield import MatterSimCalculator
        return MatterSimCalculator(load_path=model_path, device=device)

    if "UMA" in ml_model:
        if task_name not in _UMA_TASKS:
            raise ValueError(f"Unknown UMA task_name '{task_name}'. Expected one of: {', '.join(_UMA_TASKS)}.")
        from fairchem.core import pretrained_mlip
        from fairchem.core.calculate.ase_calculator import FAIRChemCalculator
        predictor = pretrained_mlip.get_predict_unit(model, device=device)
        return FAIRChemCalculator(predictor, task_name=task_name)

    if "SevenNet" in ml_model:
        try:
            from sevenn.calculator import SevenNetCalculator
        except ImportError:  # sevenn < 0.10 shipped it under a different module
            from sevenn.sevennet_calculator import SevenNetCalculator
        # Prefer an existing local checkpoint; otherwise fall back to the
        # pretrained keyword (``--model``), defaulting to the SevenNet-0
        # universal potential.
        if model_path and os.path.exists(model_path):
            checkpoint = model_path
        else:
            checkpoint = model or "7net-0"
        kwargs = {"device": device}
        # ``get_cmdline`` always forwards ``--task_name``; treat an unset value
        # (Python ``None`` stringified, empty) as "no modal".
        if task_name and str(task_name).lower() not in ("none", ""):
            kwargs["modal"] = task_name
        return SevenNetCalculator(checkpoint, **kwargs)

    if "GRACE" in ml_model:
        # GRACE is TensorFlow-based and picks its device from the environment;
        # honour a ``cpu`` request by hiding the GPUs before TF is imported.
        if device and str(device).lower().startswith("cpu"):
            os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
        if model_path and os.path.exists(model_path):
            from tensorpotential.calculator import TPCalculator
            return TPCalculator(model_path)
        from tensorpotential.calculator import grace_fm
        return grace_fm(model or "GRACE-2L-OMAT")

    raise ValueError(
        f"Unknown ML_model '{ml_model}'. Expected one of: "
        "MACE, uPET, UMA, MatterSim, SevenNet, GRACE.")
