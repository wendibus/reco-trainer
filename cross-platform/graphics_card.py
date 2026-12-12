"""The graphics card: what this computer has, whether the user lets the app use an AMD or Intel card,
and the state of AMD training with ROCm.

Standard library only. Nothing here installs or starts a job: the setup, the test and the diagnosis
report need run_logged and the job list and stay in local_worker. Must never import local_worker,
which runs as a script (__main__).
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import amd_training
import teachers
import vlm
from worker_base import ml_venv, venv_python_path
from worker_state import STATE, localized


# --- What this computer has ---

_ACCELERATOR_CACHE: dict[str, dict] = {}


def hardware_summary() -> dict:
    memory = 0
    try:
        memory = int(os.sysconf("SC_PHYS_PAGES")) * int(os.sysconf("SC_PAGE_SIZE"))
    except (AttributeError, OSError, TypeError, ValueError):
        if os.name == "nt":  # no sysconf on Windows: the hardware line showed "? GB"
            import gpu_diagnosis  # standard library only

            memory = gpu_diagnosis.windows_memory_bytes()
    machine = platform.machine()
    return {
        "machine": machine,
        "cpuCores": os.cpu_count() or 1,
        "memoryGB": round(memory / (1024 ** 3)) if memory else None,
        # A structured {"kind": ..., "gpuName": ...} rather than a pre-rendered
        # label - this used to be a hardcoded German (or English, for the Apple
        # case) string baked in here regardless of the UI's selected language,
        # since this function has no idea which language the client is using.
        # The frontend renders the actual localized label from "kind".
        "accelerator": {"kind": "apple-gpu"} if sys.platform == "darwin" and machine == "arm64" else non_apple_accelerator(),
    }


def detect_nvidia_gpu_name() -> str | None:
    """Raw GPU presence via nvidia-smi, independent of whether PyTorch itself
    was built with CUDA support - used both for the pre-setup hardware label
    and to decide whether "ML einrichten" should install a CUDA build of
    torch (see ml_action's "setup" branch).
    """
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return None
    try:
        result = subprocess.run(
            [nvidia_smi, "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip().splitlines()[0] if result.returncode == 0 and result.stdout.strip() else None


def nvidia_vram_gb() -> float | None:
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return None
    try:
        result = subprocess.run([nvidia_smi, "--query-gpu=memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5, check=False)
        return float(result.stdout.strip().splitlines()[0]) / 1024 if result.returncode == 0 and result.stdout.strip() else None
    except (OSError, subprocess.TimeoutExpired, ValueError, IndexError):
        return None


_TIER_CACHE: dict[str, str] = {}


def detected_tier() -> str:
    """strong / medium / weak for this machine (see teachers.choose_tier), without PyTorch."""
    if "tier" not in _TIER_CACHE:
        memory_gb = 0.0
        try:
            memory_gb = int(os.sysconf("SC_PHYS_PAGES")) * int(os.sysconf("SC_PAGE_SIZE")) / 1024**3
        except (AttributeError, OSError, TypeError, ValueError):
            pass
        if sys.platform == "darwin" and platform.machine() == "arm64":
            _TIER_CACHE["tier"] = teachers.choose_tier("mps", memory_gb=memory_gb)
        else:
            vram = nvidia_vram_gb()
            graphics = teachers.directml_graphics() if (not vram and os.name == "nt" and amd_choice() == "yes") else None
            _TIER_CACHE["tier"] = (
                teachers.choose_tier("cuda", vram_gb=vram) if vram
                else teachers.choose_tier("directml", vram_gb=graphics["vramGB"]) if graphics
                else teachers.choose_tier("cpu")
            )
    return _TIER_CACHE["tier"]


def non_apple_accelerator() -> dict:
    """Best-effort accelerator info for Windows/Linux, as {"kind": ..., "gpuName": ...}
    rather than a rendered label (see hardware_summary()) - "kind" is one of
    "cuda", "cpu-no-cuda", "cpu-directml", "cuda-pending", "cpu".
    "cpu-directml": PyTorch trains on the CPU, detection runs on the GPU through ONNX Runtime
    with DirectML (AMD or Intel graphics on Windows, see accelerated_model in ml_worker).

    Previously this branch was hardcoded to "CPU" unconditionally, so Windows
    users with a working NVIDIA GPU had no way to tell from the app whether
    it was actually being used - the /api/status poll (every 900ms, see
    page.tsx) meant this couldn't just shell out to the venv's torch on every
    call, so the result is cached by venv path once computed (recomputing on
    a fresh venv path covers "just finished ML setup" / "reinstalled with a
    different torch build" without re-probing every second).
    """
    rocm = rocm_status()
    if rocm and rocm.get("enabled"):
        return {"kind": "rocm-directml", "gpuName": rocm.get("device") or rocm.get("card")}
    root = STATE.project_root
    if root is not None:
        venv_python = venv_python_path(ml_venv(root))
        if venv_python.is_file():
            cache_key = str(venv_python)
            cached = _ACCELERATOR_CACHE.get(cache_key)
            if cached is not None:
                return cached
            try:
                probe = (
                    "import json, torch\n"
                    "available = torch.cuda.is_available()\n"
                    "try:\n"
                    "    import onnxruntime\n"
                    "    directml = 'DmlExecutionProvider' in onnxruntime.get_available_providers()\n"
                    "except Exception:\n"
                    "    directml = False\n"
                    "print(json.dumps({'cuda': available, 'name': torch.cuda.get_device_name(0) if available else None, 'directml': directml}))"
                )
                result = subprocess.run(
                    [str(venv_python), "-c", probe],
                    capture_output=True, text=True, timeout=8, check=False,
                )
                if result.returncode == 0 and result.stdout.strip():
                    payload = json.loads(result.stdout.strip().splitlines()[-1])
                    info = (
                        {"kind": "cuda", "gpuName": payload["name"]} if payload.get("cuda") and payload.get("name")
                        else {"kind": "cuda"} if payload.get("cuda")
                        else {"kind": "cpu-directml", "gpuName": (teachers.directml_graphics() or {}).get("name")} if payload.get("directml") and amd_choice() == "yes"
                        else {"kind": "cpu-no-cuda"}
                    )
                    _ACCELERATOR_CACHE[cache_key] = info
                    return info
            except (OSError, subprocess.TimeoutExpired, ValueError, json.JSONDecodeError, KeyError):
                pass
    # No venv yet (or its torch probe failed) - fall back to raw GPU presence
    # via nvidia-smi so the hint isn't just "CPU" before ML setup has even
    # run. Cached under a fixed key since this doesn't depend on the venv and
    # hardware presence doesn't change mid-session.
    pre_setup_cached = _ACCELERATOR_CACHE.get("pre-setup")
    if pre_setup_cached is not None:
        return pre_setup_cached
    name = detect_nvidia_gpu_name()
    info = {"kind": "cuda-pending", "gpuName": name} if name else {"kind": "cpu"}
    _ACCELERATOR_CACHE["pre-setup"] = info
    return info


# --- AMD / Intel graphics on Windows: ask once ---

_GPU_CHOICE: dict = {}


def gpu_choice_file() -> Path | None:
    base = vlm.app_data_dir()
    return base / "gpu-choice.json" if base is not None else None


def amd_choice() -> str | None:
    """"yes" (use the AMD/Intel card: DirectML + Vulkan), "no" (CPU only) or None (not asked yet).
    Kept per computer, like the shared ML environment."""
    if "choice" not in _GPU_CHOICE:
        value = None
        path = gpu_choice_file()
        try:
            if path is not None and path.is_file():
                value = json.loads(path.read_text(encoding="utf-8")).get("amd")
        except (OSError, ValueError, AttributeError):
            value = None
        _GPU_CHOICE["choice"] = value if value in {"yes", "no"} else None
    return _GPU_CHOICE["choice"]


def save_amd_choice(choice: str) -> None:
    if choice not in {"yes", "no"}:
        raise RuntimeError(localized("Ungültige Auswahl.", "Invalid choice.", "Selección no válida.", "Choix non valide."))
    _GPU_CHOICE["choice"] = choice
    path = gpu_choice_file()
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        card = (amd_offer() or {}).get("card")
        path.write_text(json.dumps({"amd": choice, "card": card, "decidedAt": datetime.now(timezone.utc).isoformat()}, indent=2), encoding="utf-8")
    # The hardware line and the tier depend on the choice.
    _ACCELERATOR_CACHE.clear()
    _TIER_CACHE.clear()


def amd_offer() -> dict | None:
    """{"card", "choice"} on Windows x64 without an NVIDIA GPU (so no CUDA) but with an AMD or
    Intel graphics card, else None. RECO_SIMULATE_AMD=1 pretends such a card (for developing the
    dialogs on another computer)."""
    if "card" not in _GPU_CHOICE:
        card = None
        if os.environ.get("RECO_SIMULATE_AMD") == "1":
            card = {"name": "AMD Radeon RX 7800 XT (simulated)", "vendor": "amd", "vramGB": 16.0}
        elif os.name == "nt" and platform.machine().lower() in {"amd64", "x86_64"} and not detect_nvidia_gpu_name():
            card = teachers.directml_graphics()
        _GPU_CHOICE["card"] = card
    card = _GPU_CHOICE["card"]
    return {"card": card, "choice": amd_choice()} if card else None


def wants_directml(nvidia_gpu: str | None) -> bool:
    """Windows x64 without a usable NVIDIA GPU: PyTorch only has the CPU there, but ONNX Runtime
    with DirectML reaches any DirectX 12 GPU (AMD, Intel), see accelerated_model in ml_worker."""
    return os.name == "nt" and not nvidia_gpu and platform.machine().lower() in {"amd64", "x86_64"} and amd_choice() == "yes"


def gpu_environment() -> dict[str, str]:
    """Without a "yes", ml_worker leaves the AMD/Intel card alone: detection stays on PyTorch
    (CPU) and the VLM uses the CPU build. Variables the user set themselves win."""
    if amd_offer() is None or amd_choice() == "yes":
        return {}
    wanted = {"RECO_ONNX_INFERENCE": "off", "RECO_VLM_RUNTIME": "cpu"}
    return {key: value for key, value in wanted.items() if key not in os.environ}


# --- AMD training with ROCm on Windows (see amd_training.py) ---

# ROCM_SDK_TARGET_FAMILY: AMD's rocm_sdk otherwise runs offload-arch in every process (data loaders
# too) to pick the target family, which fails on paths with spaces ("Reco Trainer") and fills the log
# with "Unknown command line argument". AMD's Windows build only has "custom", its fallback anyway.
ROCM_TRAINING_ENV = {"RECO_ONNX_INFERENCE": "off", "PYTHONUTF8": "1", "ROCM_SDK_TARGET_FAMILY": "custom"}


def rocm_folder() -> Path | None:
    return amd_training.env_dir(vlm.app_data_dir())


def rocm_status() -> dict | None:
    return amd_training.status(rocm_folder(), (amd_offer() or {}).get("card"))


def rocm_training_env() -> dict[str, str]:
    """Environment of the training steps in the ROCm environment. YOLO starts without MIOpen right
    away when the check after the install found that its BatchNorm kernel does not compile."""
    return {**ROCM_TRAINING_ENV, **({"RECO_NO_MIOPEN": "1"} if amd_training.miopen_broken(rocm_folder()) else {})}


def rocm_training_executable(default: Path) -> tuple[Path, bool]:
    """The ROCm environment's Python when AMD training is set up and switched on."""
    python = amd_training.training_python(rocm_folder()) if rocm_status() else None
    if python is None:
        return default, False
    STATE.append_log(localized(
        "Training auf der AMD-Karte (ROCm).", "Training on the AMD card (ROCm).",
        "Entrenamiento en la tarjeta AMD (ROCm).", "Entraînement sur la carte AMD (ROCm).",
    ))
    return python, True


def remember_rocm_problem(problem: str | None) -> None:
    folder = rocm_folder()
    if folder is None or not folder.is_dir():
        return
    state = amd_training.read_state(folder)
    if problem is None:
        state.pop("problem", None)
    else:
        state["problem"] = {"message": problem[-400:], "at": datetime.now(timezone.utc).isoformat()}
    try:
        amd_training.write_state(folder, state)
    except OSError:
        pass


def set_rocm_enabled(enabled: bool) -> None:
    folder = rocm_folder()
    if folder is None or not amd_training.ready(folder):
        raise RuntimeError(localized("AMD-Training ist nicht eingerichtet.", "AMD training is not set up.", "El entrenamiento AMD no está configurado.", "L’entraînement AMD n’est pas configuré."))
    state = amd_training.read_state(folder)
    state["enabled"] = bool(enabled)
    amd_training.write_state(folder, state)
    _ACCELERATOR_CACHE.clear()
