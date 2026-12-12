"""Checks PyTorch in an environment and repairs it: the CUDA build for an NVIDIA card, else the CPU build.

Standard library only. Must never import local_worker,
which runs as a script (__main__).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from worker_run import run_logged
from worker_state import STATE, localized


CPU_TORCH_INDEX_URL = "https://download.pytorch.org/whl/cpu"


def torch_import_error(venv_python: Path) -> str | None:
    """None when `import torch` works inside the ML environment, else the last line of the error.

    A CUDA build of PyTorch can install cleanly and still fail to load (WinError 127 on
    c10_cuda.dll: NVIDIA driver too old for the CUDA version, missing Visual C++ runtime,
    a clashing DLL). Only importing it shows that.
    """
    try:
        result = subprocess.run(
            [str(venv_python), "-c", "import torch"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600, check=False,
        )
    except (OSError, subprocess.SubprocessError) as error:
        return str(error)
    if result.returncode == 0:
        return None
    lines = [line.strip() for line in (result.stderr or result.stdout or "").splitlines() if line.strip()]
    return lines[-1] if lines else f"exit code {result.returncode}"


# Run inside the ML environment: which PyTorch is installed, and does the NVIDIA card really compute with it?
CUDA_CHECK_SCRIPT = """
import json, torch
info = {"version": torch.__version__, "cuda": torch.version.cuda, "available": torch.cuda.is_available(), "works": False}
try:
    import torchvision
    info["vision"] = torchvision.__version__
except Exception:
    info["vision"] = None
if info["available"]:
    try:
        info["works"] = float((torch.ones(2, device="cuda") * 2).sum().item()) == 4.0
    except Exception as error:
        info["error"] = str(error)[:300]
print(json.dumps(info))
"""
# Current CUDA builds of PyTorch, tried in this order. cu121 stops at torch 2.5, so a newer RF-DETR
# pulls a CPU build from PyPI over it, which is how an NVIDIA card ends up unused.
# cu128 first: it is the only one for RTX 50 (Blackwell) cards; older cards fall back to cu126.
CUDA_TORCH_INDEXES = ("cu128", "cu126")


def torch_cuda_report(venv_python: Path) -> dict:
    try:
        check = subprocess.run([str(venv_python), "-c", CUDA_CHECK_SCRIPT], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300, check=False)
        return json.loads(check.stdout.strip().splitlines()[-1])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return {}


def cuda_build_older_than_12_8(cuda_version: object) -> bool:
    """True for a PyTorch CUDA build such as "12.1" or "11.8": too old for RTX 50 (Blackwell) cards."""
    try:
        major, minor = (int(part) for part in str(cuda_version).split(".")[:2])
    except ValueError:
        return False
    return (major, minor) < (12, 8)


def ensure_cuda_torch(venv_python: Path) -> None:
    """After installing the ML packages on Windows with an NVIDIA card: if PyTorch is a CPU build
    (the CUDA build got replaced while RF-DETR was installed), install the matching CUDA build of
    the same version. Never fatal: without it, training simply stays on the CPU."""
    report = torch_cuda_report(venv_python)
    if not report or report.get("works"):
        return
    indexes = CUDA_TORCH_INDEXES
    if report.get("cuda") and cuda_build_older_than_12_8(report.get("cuda")):
        # A CUDA build older than 12.8 that the card cannot compute with: typically an RTX 50
        # (Blackwell) card, which needs cu128. Try that build instead of giving up.
        STATE.append_log(localized(
            f"PyTorch hat CUDA {report.get('cuda')}, das diese NVIDIA-Karte nicht nutzen kann. Installiere die CUDA-12.8-Version …",
            f"PyTorch has CUDA {report.get('cuda')}, which this NVIDIA card cannot use. Installing the CUDA 12.8 build …",
            f"PyTorch tiene CUDA {report.get('cuda')}, que esta tarjeta NVIDIA no puede usar. Instalando la versión CUDA 12.8 …",
            f"PyTorch a CUDA {report.get('cuda')}, que cette carte NVIDIA ne peut pas utiliser. Installation de la version CUDA 12.8 …",
        ))
        indexes = ("cu128",)
    elif report.get("cuda") and "kernel image" in str(report.get("error") or "").lower():
        # A cu128 build without kernels for this card: newer cu128 builds dropped older cards
        # (GTX 10 series and earlier), which still run on cu126.
        STATE.append_log(localized(
            f"PyTorch mit CUDA {report.get('cuda')} unterstützt diese NVIDIA-Karte nicht. Installiere die CUDA-12.6-Version …",
            f"PyTorch with CUDA {report.get('cuda')} does not support this NVIDIA card. Installing the CUDA 12.6 build …",
            f"PyTorch con CUDA {report.get('cuda')} no es compatible con esta tarjeta NVIDIA. Instalando la versión CUDA 12.6 …",
            f"PyTorch avec CUDA {report.get('cuda')} ne prend pas en charge cette carte NVIDIA. Installation de la version CUDA 12.6 …",
        ))
        indexes = ("cu126",)
    elif report.get("cuda"):
        # A current CUDA build is there but the card does not compute with it: reinstalling does not help.
        STATE.append_log(localized(
            f"PyTorch hat CUDA {report.get('cuda')}, nutzt die NVIDIA-Karte aber nicht ({report.get('error') or 'Treiber oder Karte nicht unterstützt'}). Das Training läuft auf der CPU.",
            f"PyTorch has CUDA {report.get('cuda')} but does not use the NVIDIA card ({report.get('error') or 'driver or card not supported'}). Training runs on the CPU.",
            f"PyTorch tiene CUDA {report.get('cuda')} pero no usa la tarjeta NVIDIA ({report.get('error') or 'controlador o tarjeta no compatibles'}). El entrenamiento se ejecuta en la CPU.",
            f"PyTorch a CUDA {report.get('cuda')} mais n’utilise pas la carte NVIDIA ({report.get('error') or 'pilote ou carte non pris en charge'}). L’entraînement se fait sur le CPU.",
        ))
        return
    base = str(report.get("version", "")).split("+")[0]
    vision = str(report.get("vision") or "").split("+")[0]
    if not base or not vision:
        return
    if not report.get("cuda"):
        STATE.append_log(localized(
            "PyTorch ist eine CPU-Version, obwohl eine NVIDIA-Karte da ist. Installiere die CUDA-Version …",
            "PyTorch is a CPU build although an NVIDIA card is present. Installing the CUDA build …",
            "PyTorch es una versión de CPU aunque hay una tarjeta NVIDIA. Instalando la versión CUDA …",
            "PyTorch est une version CPU alors qu’une carte NVIDIA est présente. Installation de la version CUDA …",
        ))
    for index in indexes:
        installed = False
        # First the same version as the CPU build; the CUDA indexes lag behind PyPI by a release or
        # two (torch 2.15 had no cu126/cu128 build yet), so then the newest build the index has.
        for packages in ([f"torch=={base}", f"torchvision=={vision}"], ["torch", "torchvision"]):
            try:
                run_logged([str(venv_python), "-m", "pip", "install", "--force-reinstall", "--no-deps", *packages, "--index-url", f"https://download.pytorch.org/whl/{index}"])
                installed = True
                break
            except RuntimeError as error:
                STATE.append_log(f"CUDA {index}: {error}")
        if not installed:
            continue
        after = torch_cuda_report(venv_python)
        if after.get("works"):
            used = str(after.get("version") or base).split("+")[0]
            STATE.append_log(localized(f"Die NVIDIA-Karte wird jetzt genutzt (PyTorch {used}, {index}).", f"The NVIDIA card is used now (PyTorch {used}, {index}).", f"Ahora se usa la tarjeta NVIDIA (PyTorch {used}, {index}).", f"La carte NVIDIA est maintenant utilisée (PyTorch {used}, {index})."))
            return
    STATE.append_log(localized(
        "Die CUDA-Version von PyTorch konnte nicht eingerichtet werden. Das Training läuft auf der CPU.",
        "The CUDA build of PyTorch could not be set up. Training runs on the CPU.",
        "No se pudo configurar la versión CUDA de PyTorch. El entrenamiento se ejecuta en la CPU.",
        "La version CUDA de PyTorch n’a pas pu être configurée. L’entraînement se fait sur le CPU.",
    ))


def ensure_torch_importable(venv_python: Path) -> None:
    """After installing the ML packages: make sure PyTorch actually loads, else switch to the CPU build.

    The CPU build always works, just slower. If even that does not load, raise a clear error
    instead of leaving an environment that only fails later, in the middle of training.
    """
    error = torch_import_error(venv_python)
    if error is None:
        return
    STATE.append_log(localized(
        f"PyTorch lässt sich nicht laden ({error}). Wechsle zur CPU-Version von PyTorch …",
        f"PyTorch cannot be loaded ({error}). Switching to the CPU build of PyTorch …",
        f"No se puede cargar PyTorch ({error}). Cambiando a la versión de CPU de PyTorch …",
        f"PyTorch ne peut pas être chargé ({error}). Passage à la version CPU de PyTorch …",
    ))
    STATE.update(message=localized(
        "PyTorch mit CUDA lässt sich nicht laden - richte die CPU-Version ein …",
        "PyTorch with CUDA cannot be loaded - setting up the CPU build …",
        "No se puede cargar PyTorch con CUDA - configurando la versión de CPU …",
        "PyTorch avec CUDA ne peut pas être chargé - configuration de la version CPU …",
    ))
    run_logged([str(venv_python), "-m", "pip", "uninstall", "-y", "torch", "torchvision", "torchaudio"])
    install = [str(venv_python), "-m", "pip", "install", "torch", "torchvision"]
    if sys.platform != "darwin":
        install += ["--index-url", CPU_TORCH_INDEX_URL]
    run_logged(install)
    error = torch_import_error(venv_python)
    if error is not None:
        raise RuntimeError(localized(
            f"PyTorch lässt sich auch in der CPU-Version nicht laden: {error}\n"
            "Unter Windows hilft meist das „Microsoft Visual C++ Redistributable (x64)“ von Microsoft und ein Neustart.",
            f"PyTorch cannot be loaded even as the CPU build: {error}\n"
            "On Windows, installing the \u201cMicrosoft Visual C++ Redistributable (x64)\u201d from Microsoft and restarting usually helps.",
            f"PyTorch no se puede cargar ni siquiera en la versión de CPU: {error}\n"
            "En Windows suele ayudar instalar el \u201cMicrosoft Visual C++ Redistributable (x64)\u201d y reiniciar.",
            f"PyTorch ne peut pas être chargé même en version CPU : {error}\n"
            "Sous Windows, l’installation de « Microsoft Visual C++ Redistributable (x64) » puis un redémarrage aident généralement.",
        ))
    STATE.append_log(localized(
        "PyTorch (CPU) wurde eingerichtet. Das Training läuft damit, aber langsamer als mit einer funktionierenden GPU.",
        "PyTorch (CPU) is set up. Training works, but more slowly than with a working GPU.",
        "PyTorch (CPU) está configurado. El entrenamiento funciona, pero más lento que con una GPU operativa.",
        "PyTorch (CPU) est configuré. L’entraînement fonctionne, mais plus lentement qu’avec un GPU opérationnel.",
    ))
