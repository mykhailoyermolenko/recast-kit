"""Pinned SCAIL-2 Colab runtime setup, conversion and capacity guards.

Only stdlib is imported at module import time.  Torch, safetensors and
huggingface_hub are imported inside the operations that actually need them.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Iterable
from urllib.parse import urlparse
from urllib.request import Request, urlopen

SOURCE_COMMIT = "78fe19576bb06be96c2375e088574a262a300edb"
POSE_COMMIT = "519c7f54cb972e7f92684213b7ef6c3e05a8f3b2"
FAST_LORA_SHA256 = "5c324ada09cfa447844f5d9a57240463a515de38270ef40c7513d74be3e64e72"

SOURCE_REPO_URL = "https://github.com/zai-org/SCAIL-2.git"
POSE_REPO_URL = "https://github.com/zai-org/SCAIL-Pose.git"
SCAIL2_REPO_ID = "zai-org/SCAIL-2"
SCAIL2_REVISION = "150cc0ca4e98e50e60b9295dacde39442fdccab2"
SAM3_REPO_ID = "facebook/sam3"
SAM3_REVISION = "3c879f39826c281e95690f02c7821c4de09afae7"
SAM3_FILENAME = "sam3.pt"
SAM3_SHA256 = "9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e"
FAST_LORA_REPO_ID = "RunningHubAI/rh-lightx2v-i2v-14b-480p-cfg-step-distill-rank128-lora"
FAST_LORA_REVISION = "9b2d948ffd0ba324da7f79c76a002bd9416406a6"
FAST_LORA_FILENAME = "lightx2v_I2V_14B_480p_cfg_step_distill_rank128_bf16.safetensors"

SOURCE_CHECKPOINT_REL = "model/1/fsdp2_rank_0000_checkpoint.pt"
SOURCE_CHECKPOINT_SIZE = 65_582_563_395
SOURCE_CHECKPOINT_SHA256 = "d6c73e94c57eb36e6351c800d1228e41ed7e45db1ccf410dd875bcfdd2945e7f"
CONVERTED_ESTIMATE_BYTES = 32_791_281_698
DISK_PEAK_BYTES = 117_709_883_604  # all assets + source + BF16 output
DISK_PEAK_GIB = DISK_PEAK_BYTES / 2**30
DISK_MARGIN_GIB = 8.0
DISK_REQUIRED_GIB = DISK_PEAK_GIB + DISK_MARGIN_GIB
MIN_RUNTIME_RAM_GIB = 60.0
MIN_CONVERSION_RAM_GIB = 48.0
MIN_VRAM_GIB = 40.0
RECOMMENDED_RAM_GIB = 83.0
SUPPORTED_PYTHONS = ((3, 10), (3, 11), (3, 12))
BOOTSTRAP_PYTHON = "3.12"
TORCH_PIN = "2.8.0"
TORCHVISION_PIN = "0.23.0"
TORCH_INDEX_CU128 = "https://download.pytorch.org/whl/cu128"
FLASH_ATTN_VERSION = "2.8.3.post2"
FLASH_ATTN_TAG = "v2.8.3.post2"
FLASH_ATTN_RELEASE_API = f"https://api.github.com/repos/Dao-AILab/flash-attention/releases/tags/{FLASH_ATTN_TAG}"
CLIP_GIT_COMMIT = "7ffa84b3bfa40c42ecc1c77147a855e69cb2dd40"
CLIP_DIRECT_URL = f"git+https://github.com/ultralytics/CLIP.git@{CLIP_GIT_COMMIT}"
CLIP_REQUIREMENT = f"clip @ {CLIP_DIRECT_URL}"
EXTRA_REQUIREMENTS = (CLIP_REQUIREMENT,)


@dataclass(frozen=True)
class Asset:
    relative_path: str
    repo_id: str
    revision: str
    filename: str
    size: int
    sha256: str


def _wan(path: str, size: int, sha256: str) -> Asset:
    return Asset(path, SCAIL2_REPO_ID, SCAIL2_REVISION, path, size, sha256)


WAN_ASSETS = (
    _wan("umt5-xxl/models_t5_umt5-xxl-enc-bf16.pth", 11_361_920_418,
         "7cace0da2b446bbbbc57d031ab6cf163a3d59b366da94e5afe36745b746fd81d"),
    _wan("Wan2.1_VAE.pth", 507_609_880,
         "38071ab59bd94681c686fa51d75a1968f64e470262043be31f7a094e442fd981"),
    _wan("models_clip_open-clip-xlm-roberta-large-vit-huge-14-onlyvisual.pth", 2_528_485_611,
         "020daacf4c0ce94284df584d243cefb6ddfadefff8772226a8e85431df5de2da"),
    _wan("umt5-xxl/spiece.model", 4_548_313,
         "e3909a67b780650b35cf529ac782ad2b6b26e6d1f849d3fbb6a872905f452458"),
    _wan("umt5-xxl/tokenizer.json", 16_837_417,
         "6e197b4d3dbd71da14b4eb255f4fa91c9c1f2068b20a2de2472967ca3d22602b"),
    _wan("umt5-xxl/tokenizer_config.json", 61_728,
         "ed9a3a8b0faa71a70a32847e0435fe036e6e112d4df4edb7bb48a921e344dc05"),
    _wan("umt5-xxl/special_tokens_map.json", 6_623,
         "7b8a9f5040adb67b5805abdfd42c1f8d0f3d0e711f10726580eb3789cd0ad61d"),
)
SOURCE_ASSET = _wan(SOURCE_CHECKPOINT_REL, SOURCE_CHECKPOINT_SIZE, SOURCE_CHECKPOINT_SHA256)
SAM3_ASSET = Asset("sam3.pt", SAM3_REPO_ID, SAM3_REVISION, SAM3_FILENAME,
                   3_450_062_241, SAM3_SHA256)
FAST_LORA_ASSET = Asset(FAST_LORA_FILENAME, FAST_LORA_REPO_ID, FAST_LORA_REVISION,
                        FAST_LORA_FILENAME, 1_466_506_280, FAST_LORA_SHA256)
T5_TOKENIZER_FILES = (
    "umt5-xxl/spiece.model",
    "umt5-xxl/tokenizer.json",
    "umt5-xxl/tokenizer_config.json",
    "umt5-xxl/special_tokens_map.json",
)

# Non-tokenizer packages needed by the official code and the replacement-only
# SAM3 path.  Pose/NLF/DWPose packages and models are deliberately absent.
DEPENDENCY_PINS = {
    "numpy": "1.26.4",
    "transformers": "4.51.3",
    "diffusers": "0.35.1",
    "tokenizers": "0.21.1",
    "timm": "1.0.31",
    "accelerate": "1.6.0",
    "huggingface-hub": "0.34.0",
    "safetensors": "0.5.3",
    "sentencepiece": "0.2.0",
    "opencv-python": "4.11.0.86",
    "imageio": "2.37.0",
    "imageio-ffmpeg": "0.6.0",
    "decord": "0.6.0",
    "einops": "0.8.0",
    "moviepy": "1.0.3",
    "ultralytics": "8.4.215",
    "ftfy": "6.3.1",
    "easydict": "1.13",
    "tqdm": "4.67.1",
    "psutil": "7.0.0",
}
_REQUIRED_PACKAGES = tuple(name for name in DEPENDENCY_PINS if name != "psutil") + (
    "torch", "torchvision", "flash-attn", "clip",
)
_MIN_VERSIONS = {
    "torch": (2, 4, 0), "torchvision": (0, 19, 0), "numpy": (1, 23, 5),
    "opencv-python": (4, 9, 0, 80), "diffusers": (0, 31, 0),
    "transformers": (4, 49, 0), "tokenizers": (0, 20, 3),
    "accelerate": (1, 1, 1), "ultralytics": (8, 3, 237),
    "safetensors": (0, 4, 5), "huggingface-hub": (0, 26, 0),
    "flash-attn": (2, 8, 3), "timm": (1, 0, 31), "clip": (1, 0),
}
_EXCLUDED_POSE_STACK = (
    "mmpose", "mmcv", "mmengine", "openmim", "taichi", "onnxruntime-gpu",
    "controlnet_aux", "webdataset", "NLFPoseExtract", "DWPoseProcess",
)
_PACKAGE_SCAN = (
    "torch", "torchvision", "numpy", "opencv-python", "diffusers", "transformers",
    "tokenizers", "accelerate", "huggingface-hub", "safetensors", "sentencepiece",
    "timm", "clip", "decord", "einops", "imageio", "imageio-ffmpeg", "moviepy",
    "ultralytics",
    "ftfy", "easydict", "tqdm", "psutil", "flash-attn",
)

_PATCH_MARKER = "RECAST_SCAIL2_MEMORY_SAFE_BF16_V1"
_UPSTREAM_SCAIL_LOADER = '''        logging.info(f"Creating WanSCAILModel from {scail_safetensors_path}")
        self.model = SCAIL2Model.from_config(scail_config_path)
        state_dict = load_file(scail_safetensors_path)
        self.model.load_state_dict(state_dict)
'''
_PATCHED_SCAIL_LOADER = f'''        # {_PATCH_MARKER}: official architecture, meta BF16 construction and
        # assign=True loader to avoid a duplicate BF16 CPU checkpoint in RAM.
        logging.info(f"Creating WanSCAILModel from {{scail_safetensors_path}}")
        _recast_previous_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.bfloat16)
            with torch.device("meta"):
                self.model = SCAIL2Model.from_config(scail_config_path)
        finally:
            torch.set_default_dtype(_recast_previous_dtype)
        state_dict = load_file(scail_safetensors_path, device="cpu")
        self.model.load_state_dict(state_dict, strict=True, assign=True)
        del state_dict
        # freqs is intentionally unregistered upstream and is not in state_dict.
        from .modules.model_scail2 import rope_params as _recast_rope_params
        _recast_head_dim = self.model.dim // self.model.num_heads
        self.model.freqs = torch.cat([
            _recast_rope_params(8192, _recast_head_dim - 4 * (_recast_head_dim // 6)),
            _recast_rope_params(8192, 2 * (_recast_head_dim // 6)),
            _recast_rope_params(8192, 2 * (_recast_head_dim // 6)),
        ], dim=1)
'''
_UPSTREAM_LORA_FUNCTION = '''import torch

def fuse_lora_with_diff_b(
    model: torch.nn.Module,
    lora_state_dict: dict[str, torch.Tensor],
    alpha: float = 1.0,
):
    model_state = model.state_dict()

    lora_keys = [k for k in lora_state_dict.keys() if k.endswith(".lora_down.weight")]

    for lora_key in lora_keys:
        prefix = lora_key[:-len(".lora_down.weight")]

        lora_down_key = lora_key
        lora_up_key = prefix + ".lora_up.weight"
        lora_diff_b_key = prefix + ".diff_b"

        if lora_up_key not in lora_state_dict:
            print(f"[Warning] {lora_up_key} not in LoRA model")
            continue

        weight_key = prefix + ".weight"
        bias_key = prefix + ".bias"
        if weight_key.startswith("diffusion_model."):
            weight_key = weight_key[len("diffusion_model."):]
        if bias_key.startswith("diffusion_model."):
            bias_key = bias_key[len("diffusion_model."):]
        
        if weight_key not in model_state:
            print(f"[Skip] {weight_key} not in model")
            continue

        W = model_state[weight_key]
        W_down = lora_state_dict[lora_down_key]
        W_up = lora_state_dict[lora_up_key]

        delta_W = torch.matmul(W_up, W_down).to(W.dtype).to(W.device)
        model_state[weight_key] = W + alpha * delta_W

        if bias_key in model_state and lora_diff_b_key in lora_state_dict:
            diff_b = lora_state_dict[lora_diff_b_key]
            model_state[bias_key] = (
                model_state[bias_key]
                + alpha * diff_b.to(model_state[bias_key].dtype).to(model_state[bias_key].device)
            )

    model.load_state_dict(model_state)'''
_PATCHED_LORA_FUNCTION = f'''# {_PATCH_MARKER}: fuse into existing parameters, avoiding a full model state copy.
import torch


def fuse_lora_with_diff_b(
    model: torch.nn.Module,
    lora_state_dict: dict[str, torch.Tensor],
    alpha: float = 1.0,
):
    lora_keys = [k for k in lora_state_dict if k.endswith(".lora_down.weight")]
    with torch.no_grad():
        for lora_key in lora_keys:
            prefix = lora_key[:-len(".lora_down.weight")]
            lora_up_key = prefix + ".lora_up.weight"
            lora_diff_b_key = prefix + ".diff_b"
            if lora_up_key not in lora_state_dict:
                print(f"[Warning] {{lora_up_key}} not in LoRA model")
                continue
            weight_key = prefix + ".weight"
            bias_key = prefix + ".bias"
            if weight_key.startswith("diffusion_model."):
                weight_key = weight_key[len("diffusion_model."):]
            if bias_key.startswith("diffusion_model."):
                bias_key = bias_key[len("diffusion_model."):]
            try:
                param = model.get_parameter(weight_key)
            except AttributeError:
                print(f"[Skip] {{weight_key}} not in model")
                continue
            W_down = lora_state_dict[lora_key]
            W_up = lora_state_dict[lora_up_key]
            delta_W = torch.matmul(W_up, W_down).to(param.dtype).to(param.device)
            param.add_(alpha * delta_W)
            if lora_diff_b_key in lora_state_dict:
                try:
                    bias = model.get_parameter(bias_key)
                except AttributeError:
                    continue
                diff_b = lora_state_dict[lora_diff_b_key]
                bias.add_(alpha * diff_b.to(bias.dtype).to(bias.device))
'''


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_hash(path: Path, expected: str, label: str) -> str:
    actual = _sha256_file(path)
    if actual != expected:
        raise RuntimeError(f"{label} SHA256 mismatch at {path}: expected {expected}, got {actual}")
    return actual


def _write_json(path: Path, data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".tmp.", dir=path.parent)
    os.close(fd)
    try:
        Path(temporary).write_text(json.dumps(data, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    mode = path.stat().st_mode if path.exists() else None
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".tmp.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
        if mode is not None:
            os.chmod(temporary, mode)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _run_command(command: list[str], *, cwd: Path | None = None, timeout: int = 600,
                 env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    result = subprocess.run([str(x) for x in command], cwd=str(cwd) if cwd else None,
                            text=True, capture_output=True, timeout=timeout, env=env,
                            check=False)
    return result


def _checked(command: list[str], *, cwd: Path | None = None, timeout: int = 600,
             env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    result = _run_command(command, cwd=cwd, timeout=timeout, env=env)
    if result.returncode:
        stderr = (result.stderr or result.stdout or "").strip()[-4000:]
        raise RuntimeError(f"Command failed ({result.returncode}): {' '.join(command)}\n{stderr}")
    return result


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _version_tuple(value: str | None) -> tuple[int, ...]:
    if not value:
        return ()
    return tuple(int(x) for x in re.findall(r"\d+", value.split("+", 1)[0])[:5])


def _version_at_least(value: str | None, minimum: tuple[int, ...]) -> bool:
    got = list(_version_tuple(value))
    if not got:
        return False
    width = max(len(got), len(minimum))
    got += [0] * (width - len(got))
    want = list(minimum) + [0] * (width - len(minimum))
    return tuple(got) >= tuple(want)


def _nvidia_smi() -> tuple[str | None, float]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None, 0.0
    try:
        result = _run_command([exe, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"], timeout=15)
        if result.returncode or not result.stdout.strip():
            return None, 0.0
        first = result.stdout.splitlines()[0]
        name, memory = [x.strip() for x in first.rsplit(",", 1)]
        return name, float(memory) / 1024.0
    except Exception:
        return None, 0.0


def _ram_gib() -> tuple[float, float]:
    try:
        fields = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, value = line.split(":", 1)
            fields[key] = int(value.strip().split()[0])
        total = fields.get("MemTotal", 0) / 2**20
        available = fields.get("MemAvailable", fields.get("MemFree", 0)) / 2**20
        return round(total, 2), round(available, 2)
    except Exception:
        return 0.0, 0.0


def _torch_probe() -> dict:
    data = {"version": None, "cuda": False, "cuda_version": None, "vram_gb": 0.0, "gpu_name": None}
    try:
        torch = importlib.import_module("torch")
        data["version"] = getattr(torch, "__version__", None)
        data["cuda"] = bool(torch.cuda.is_available())
        data["cuda_version"] = getattr(getattr(torch, "version", None), "cuda", None)
        if data["cuda"]:
            props = torch.cuda.get_device_properties(0)
            data["vram_gb"] = round(props.total_memory / 2**30, 2)
            data["gpu_name"] = props.name
    except Exception as exc:
        data["error"] = str(exc)
    return data


def runtime_probe() -> dict:
    gpu_name, vram_gb = _nvidia_smi()
    torch_data = _torch_probe()
    if gpu_name is None:
        gpu_name = torch_data.get("gpu_name")
    if not vram_gb:
        vram_gb = float(torch_data.get("vram_gb") or 0.0)
    total_ram, available_ram = _ram_gib()
    free = shutil.disk_usage(Path.cwd()).free / 2**30
    packages = {name: _package_version(name) for name in _PACKAGE_SCAN}
    return {
        "gpu_name": gpu_name,
        "vram_gb": round(float(vram_gb), 2),
        "ram_gb": total_ram,
        "available_ram_gb": available_ram,
        "disk_free_gb": round(free, 2),
        "python": platform.python_version(),
        "packages": packages,
        "torch_version": torch_data.get("version"),
        "torch_cuda": bool(torch_data.get("cuda")),
        "torch_cuda_version": torch_data.get("cuda_version"),
        "ffmpeg": shutil.which("ffmpeg"),
        "ffprobe": shutil.which("ffprobe"),
        "platform": platform.platform(),
    }


def preflight(report: dict, require_gpu: bool = True, check_packages: bool = True) -> list[str]:
    issues: list[str] = []
    py_version = _version_tuple(str(report.get("python", "")))[:2]
    if py_version not in SUPPORTED_PYTHONS:
        issues.append("Python 3.10-3.12 is required; create the uv 3.12 venv via runtime.bootstrap_runtime().")
    if require_gpu:
        gpu = str(report.get("gpu_name") or "")
        if "A100" not in gpu:
            issues.append(f"An NVIDIA A100 is required (found {gpu or 'no GPU'}).")
        if float(report.get("vram_gb") or 0) < MIN_VRAM_GIB:
            issues.append(f"At least {MIN_VRAM_GIB:.0f} GB VRAM is required (found {report.get('vram_gb', 0)} GB).")
    available = float(report.get("available_ram_gb") or report.get("ram_gb") or 0)
    if available < MIN_RUNTIME_RAM_GIB:
        issues.append(
            f"At least {MIN_RUNTIME_RAM_GIB:.0f} GiB available RAM is required for the memory-safe BF16 loader "
            f"(found {available:.1f} GiB; {RECOMMENDED_RAM_GIB:.0f} GiB target).")
    if float(report.get("disk_free_gb") or 0) < DISK_REQUIRED_GIB:
        issues.append(
            f"At least {DISK_REQUIRED_GIB:.2f} GiB free disk is required for the {DISK_PEAK_GIB:.2f} GiB "
            f"pinned setup peak plus {DISK_MARGIN_GIB:.0f} GiB safety margin "
            f"(found {float(report.get('disk_free_gb') or 0):.2f} GiB).")
    if not report.get("ffmpeg"):
        issues.append("ffmpeg is missing from PATH.")
    if not report.get("ffprobe"):
        issues.append("ffprobe is missing from PATH.")
    if check_packages:
        if not report.get("torch_cuda"):
            issues.append("The venv torch must be CUDA-enabled; do not replace it with a CPU wheel.")
        packages = report.get("packages") or {}
        for name in _REQUIRED_PACKAGES:
            version = packages.get(name)
            if not version:
                issues.append(f"Missing required package: {name}.")
                continue
            minimum = _MIN_VERSIONS.get(name)
            if minimum and not _version_at_least(version, minimum):
                issues.append(f"{name}>={'.'.join(map(str, minimum))} required (found {version}).")
        numpy_version = packages.get("numpy")
        if numpy_version and _version_tuple(numpy_version) >= (2,):
            issues.append(f"numpy<2 is required by the pinned official stack (found {numpy_version}).")
    return issues


def _git_env() -> dict[str, str]:
    env = dict(os.environ)
    env.update({"GIT_TERMINAL_PROMPT": "0", "GCM_INTERACTIVE": "never",
                "GIT_ASKPASS": "/bin/false", "SSH_ASKPASS": "/bin/false",
                "GIT_SSH_COMMAND": "ssh -oBatchMode=yes"})
    return env


def _run_git(args: list[str], *, cwd: Path | None = None, timeout: int = 600) -> subprocess.CompletedProcess:
    return _run_command(["git", *args], cwd=cwd, timeout=timeout, env=_git_env())


def _git_stdout(args: list[str], *, cwd: Path) -> str:
    result = _run_git(args, cwd=cwd)
    if result.returncode:
        raise RuntimeError(f"git {' '.join(args)} failed: {(result.stderr or result.stdout).strip()}")
    return result.stdout.strip()


def _normalise_remote(url: str) -> str:
    url = url.strip()
    return url[:-4] if url.endswith(".git") else url


def setup_sources(repo: Path) -> None:
    repo = Path(repo)
    if repo.exists():
        if not repo.is_dir():
            raise RuntimeError(f"Source path is not a directory: {repo}")
        if repo.is_dir() and not (repo / ".git").exists():
            if any(repo.iterdir()):
                raise RuntimeError(f"{repo} is not a git checkout; refusing to overwrite its contents")
            repo.rmdir()
    repo.parent.mkdir(parents=True, exist_ok=True)
    if not repo.exists():
        _checked(["git", "init", "--quiet", str(repo)], env=_git_env())
        _checked(["git", "-C", str(repo), "remote", "add", "origin", SOURCE_REPO_URL], env=_git_env())
    remote = _git_stdout(["remote", "get-url", "origin"], cwd=repo)
    if _normalise_remote(remote) != _normalise_remote(SOURCE_REPO_URL):
        raise RuntimeError(f"{repo} has origin {remote}, expected {SOURCE_REPO_URL}")
    head_result = _run_git(["rev-parse", "--verify", "HEAD"], cwd=repo)
    head = head_result.stdout.strip() if head_result.returncode == 0 else ""
    if head != SOURCE_COMMIT:
        dirty = _git_stdout(["status", "--porcelain", "--untracked-files=no"], cwd=repo)
        if dirty:
            raise RuntimeError(f"{repo} has local changes and is not at pinned commit {SOURCE_COMMIT}")
        _checked(["git", "-C", str(repo), "fetch", "--quiet", "--depth=1", "origin", SOURCE_COMMIT], env=_git_env())
        _checked(["git", "-C", str(repo), "checkout", "--quiet", "--detach", SOURCE_COMMIT], env=_git_env())
        head = _git_stdout(["rev-parse", "HEAD"], cwd=repo)
    if head != SOURCE_COMMIT:
        raise RuntimeError(f"WAN checkout is {head}, expected {SOURCE_COMMIT}")
    _checked(["git", "-C", str(repo), "submodule", "update", "--init", "--recursive"], env=_git_env(), timeout=1800)
    pose = repo / "SCAIL-Pose"
    pose_head = _git_stdout(["rev-parse", "HEAD"], cwd=pose)
    if pose_head != POSE_COMMIT:
        raise RuntimeError(f"SCAIL-Pose checkout is {pose_head}, expected {POSE_COMMIT}")


def apply_upstream_compatibility_patch(repo: Path) -> bool:
    repo = Path(repo)
    scail_path = repo / "wan/scail.py"
    lora_path = repo / "wan/utils/lora.py"
    if not scail_path.is_file() or not lora_path.is_file():
        raise RuntimeError("Pinned WAN files are missing; run setup_sources() first")
    scail = scail_path.read_text(encoding="utf-8")
    lora = lora_path.read_text(encoding="utf-8")
    scail_patched = _PATCH_MARKER in scail
    lora_patched = _PATCH_MARKER in lora
    if scail_patched and lora_patched:
        return False
    if scail_patched != lora_patched:
        raise RuntimeError("Partial runtime compatibility patch detected; restore the pinned checkout")
    if _UPSTREAM_SCAIL_LOADER not in scail:
        raise RuntimeError("Upstream wan/scail.py drift: pinned loader snippet not found; refusing patch")
    if lora.strip() != _UPSTREAM_LORA_FUNCTION.strip():
        raise RuntimeError("Upstream wan/utils/lora.py drift: pinned fuse function not found; refusing patch")
    new_scail = scail.replace(_UPSTREAM_SCAIL_LOADER, _PATCHED_SCAIL_LOADER, 1)
    if new_scail == scail:
        raise RuntimeError("Upstream wan/scail.py drift: loader replacement made no change")
    _atomic_write_text(scail_path, new_scail)
    _atomic_write_text(lora_path, _PATCHED_LORA_FUNCTION)
    return True


def scail2_bf16_default_dtype():
    import torch
    from contextlib import contextmanager

    @contextmanager
    def _context():
        previous = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            yield
        finally:
            torch.set_default_dtype(previous)
    return _context()


def _rebuild_rope_freqs(model) -> None:
    import torch
    from wan.modules.model_scail2 import rope_params
    head_dim = model.dim // model.num_heads
    model.freqs = torch.cat([
        rope_params(8192, head_dim - 4 * (head_dim // 6)),
        rope_params(8192, 2 * (head_dim // 6)),
        rope_params(8192, 2 * (head_dim // 6)),
    ], dim=1)


def load_scail2_bf16(model_cls, config_path: Path | str, weights_path: Path | str):
    import torch
    from safetensors.torch import load_file
    with scail2_bf16_default_dtype():
        with torch.device("meta"):
            model = model_cls.from_config(str(config_path))
        state = load_file(str(weights_path), device="cpu")
        model.load_state_dict(state, strict=True, assign=True)
        del state
    _rebuild_rope_freqs(model)
    return model


class _ModuleParser:
    def __init__(self, key: str):
        self.modules = key.split(".")
        self.idx = 0

    def match(self, pattern: str) -> bool:
        parts = pattern.split(".")
        if self.idx + len(parts) > len(self.modules):
            return False
        if self.modules[self.idx:self.idx + len(parts)] != parts:
            return False
        self.idx += len(parts)
        return True

    def step(self) -> str:
        value = self.modules[self.idx]
        self.idx += 1
        return value

    def eof(self) -> bool:
        return self.idx == len(self.modules)


def _get_new_mappings(key: str, param):
    modules: list[str] = []
    parser = _ModuleParser(key)
    if not parser.match("model.diffusion_model"):
        raise ValueError(key)
    if parser.match("mixins"):
        if parser.match("adaln_layer"):
            if parser.match("adaLN_modulations"):
                modules += ["blocks", parser.step(), "modulation"]
            elif parser.match("query_layernorm_list"):
                modules += ["blocks", parser.step(), "self_attn.norm_q", parser.step()]
            elif parser.match("key_layernorm_list"):
                modules += ["blocks", parser.step(), "self_attn.norm_k", parser.step()]
            elif parser.match("cross_query_layernorm_list"):
                modules += ["blocks", parser.step(), "cross_attn.norm_q", parser.step()]
            elif parser.match("cross_key_layernorm_list"):
                modules += ["blocks", parser.step(), "cross_attn.norm_k", parser.step()]
            elif parser.match("clip_feature_key_layernorm_list"):
                modules += ["blocks", parser.step(), "cross_attn.norm_k_img", parser.step()]
            elif parser.match("clip_feature_key_value_list"):
                modules += ["blocks", parser.step(), "cross_attn"]
                prefix = ".".join(modules)
                suffix = parser.step()
                key_param, value_param = param.chunk(2, dim=0)
                return {f"{prefix}.k_img.{suffix}": key_param,
                        f"{prefix}.v_img.{suffix}": value_param}
            else:
                raise ValueError(key)
        elif parser.match("final_layer"):
            modules.append("head")
            if parser.match("adaLN_modulation"):
                modules.append("modulation")
            elif parser.match("linear"):
                modules += ["head", parser.step()]
            else:
                raise ValueError(key)
        elif parser.match("patch_embed"):
            if parser.match("proj"):
                modules.append("patch_embedding")
            elif parser.match("proj_pose"):
                modules.append("patch_embedding_pose")
            elif parser.match("proj_mask"):
                modules.append("patch_embedding_mask")
            else:
                raise ValueError(key)
            modules.append(parser.step())
        else:
            raise ValueError(key)
    elif parser.match("transformer.layers"):
        modules += ["blocks", parser.step()]
        if parser.match("attention"):
            modules.append("self_attn")
            if parser.match("dense"):
                modules += ["o", parser.step()]
            elif parser.match("query_key_value"):
                prefix = ".".join(modules)
                suffix = parser.step()
                q, k, v = param.chunk(3, dim=0)
                return {f"{prefix}.q.{suffix}": q, f"{prefix}.k.{suffix}": k,
                        f"{prefix}.v.{suffix}": v}
            else:
                raise ValueError(key)
        elif parser.match("cross_attention"):
            modules.append("cross_attn")
            if parser.match("dense"):
                modules += ["o", parser.step()]
            elif parser.match("query"):
                modules += ["q", parser.step()]
            elif parser.match("key_value"):
                prefix = ".".join(modules)
                suffix = parser.step()
                k, v = param.chunk(2, dim=0)
                return {f"{prefix}.k.{suffix}": k, f"{prefix}.v.{suffix}": v}
            else:
                raise ValueError(key)
        elif parser.match("post_cross_attention_layernorm"):
            modules += ["norm3", parser.step()]
        elif parser.match("mlp"):
            # Keep the FFN projection index exactly as official convert.py:
            # blocks.<layer>.ffn.0.* (dense_h_to_4h) and
            # blocks.<layer>.ffn.2.* (dense_4h_to_h).  Collapsing the index
            # maps both projections to the same key and loses one tensor.
            modules.append("ffn")
            if parser.match("dense_h_to_4h"):
                modules.append("0")
            elif parser.match("dense_4h_to_h"):
                modules.append("2")
            else:
                raise ValueError(key)
            modules.append(parser.step())
        else:
            raise ValueError(key)
    elif parser.match("time_embed"):
        modules += ["time_embedding", parser.step(), parser.step()]
    elif parser.match("adaln_projection"):
        modules += ["time_projection", parser.step(), parser.step()]
    elif parser.match("text_embedding"):
        modules += ["text_embedding", parser.step(), parser.step()]
    elif parser.match("clip_proj"):
        if not parser.match("proj"):
            raise ValueError(key)
        modules += ["img_emb.proj", parser.step(), parser.step()]
    else:
        raise ValueError(key)
    if not parser.eof():
        raise ValueError(key)
    return {".".join(modules): param}


def _convert_mapped(state: dict, mapping_func=None) -> tuple[dict, int]:
    import torch
    mapping_func = mapping_func or _get_new_mappings
    output = {}
    for key, value in state.items():
        mapped = mapping_func(key, value)
        for new_key, tensor in mapped.items():
            if new_key in output:
                raise RuntimeError(f"Duplicate converted tensor key: {new_key}")
            if torch.is_floating_point(tensor):
                tensor = tensor.to(torch.bfloat16).contiguous()
            output[new_key] = tensor
    return output, len(state)


def validate_conversion_mapping(state: dict) -> dict:
    """Dry-run the official key mapping without casting or saving tensors.

    ``param.chunk`` on mmap-backed checkpoint tensors only creates views, so
    this is safe to run against the real 987-tensor state before a long
    conversion.  It fails on the first unmapped key or duplicate output key
    and returns the exact mapped key set for comparison with official
    ``convert.py`` output.
    """
    if not isinstance(state, dict):
        raise RuntimeError("Checkpoint schema mismatch: expected a state dict")
    source_to_output: dict[str, str] = {}
    for key, value in state.items():
        try:
            mapped = _get_new_mappings(key, value)
        except Exception as exc:
            raise RuntimeError(f"Unmapped checkpoint tensor key: {key}") from exc
        for new_key in mapped:
            if new_key in source_to_output:
                raise RuntimeError(
                    f"Duplicate converted tensor key: {new_key} "
                    f"(from {source_to_output[new_key]} and {key})")
            source_to_output[new_key] = key
    return {
        "source_tensor_count": len(state),
        "mapped_tensor_count": len(source_to_output),
        "mapped_keys": sorted(source_to_output),
    }


def dry_run_conversion_mapping(source: Path | str, *,
                               source_sha256: str | None = None) -> dict:
    """Hash-verify and mmap-load the pinned checkpoint, then validate mapping.

    This performs no BF16 conversion and writes no converted file.  It is the
    preflight to run before paying for a full conversion.
    """
    source = Path(source)
    _verify_source_checkpoint(source, source_sha256)
    _check_conversion_capacity()
    import torch
    try:
        with torch.serialization.safe_globals(_numpy_checkpoint_safe_globals()):
            checkpoint = torch.load(source, map_location="cpu", mmap=True, weights_only=True)
    except Exception as exc:
        raise RuntimeError(
            "Trusted pinned checkpoint could not be dry-run loaded safely with "
            "weights_only=True and mmap=True. Refusing unsafe fallback.") from exc
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("module"), dict):
        raise RuntimeError("Pinned checkpoint schema mismatch: expected a top-level 'module' state dict")
    return validate_conversion_mapping(checkpoint["module"])


def _check_conversion_capacity() -> None:
    _, available = _ram_gib()
    if available and available < MIN_CONVERSION_RAM_GIB:
        raise RuntimeError(
            f"BF16 conversion needs at least {MIN_CONVERSION_RAM_GIB:.0f} GiB available RAM "
            f"(found {available:.1f} GiB).")


def _inspect_safetensors(path: Path) -> dict[str, str]:
    from safetensors import safe_open
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        return {key: str(handle.get_slice(key).get_dtype()).lower() for key in handle.keys()}


def _numpy_checkpoint_safe_globals() -> list[Any]:
    """Minimal NumPy globals present in the trusted pinned checkpoint pickle.

    The checkpoint was serialized with NumPy 1.26 (``numpy.core.multiarray``).
    NumPy 2.x renamed that module to ``numpy._core.multiarray`` and exposes
    concrete dtype classes, so the legacy module is imported explicitly and
    the pickle path is pinned to the legacy spelling.  Only the MT19937 RNG
    state's ``uint32`` dtype class is added; no generic NumPy registry is
    enabled and no global torch state is mutated.
    """
    import numpy as np
    try:
        # NumPy 1.26 (the pinned remote stack) and fresh NumPy 2 processes.
        reconstruct = importlib.import_module("numpy.core.multiarray")._reconstruct
    except ImportError:
        # NumPy 2 may reject a second legacy ALIAS import after _core has
        # already been initialized; this is the same C callable under the
        # modern module name, still exposed to pickle under the legacy path.
        reconstruct = importlib.import_module("numpy._core.multiarray")._reconstruct
    allowed: list[Any] = [
        np.dtype,
        np.ndarray,
        (reconstruct, "numpy.core.multiarray._reconstruct"),
    ]
    # NumPy >= 2 makes ``type(np.dtype(...))`` a concrete dtype subclass.
    # The sole non-tensor array in the source checkpoint is the uint32 RNG
    # state (987 tensors + MT19937 state), so uint32 is the only extra class.
    uint32_dtype = type(np.dtype("uint32"))
    if uint32_dtype is not np.dtype:
        allowed.append(uint32_dtype)
    return allowed


def _verify_source_checkpoint(source: Path, source_sha256: str | None = None) -> str:
    """Verify the trusted full checkpoint before any torch import or load.

    A caller-provided digest is never trusted as the expected value; it is
    only accepted as an assertion that must equal the pinned official SHA256.
    """
    if source_sha256 is not None and source_sha256.lower() != SOURCE_CHECKPOINT_SHA256:
        raise RuntimeError(
            f"Source checkpoint SHA256 assertion mismatch: caller supplied {source_sha256!r}, "
            f"but the pinned official checkpoint SHA256 is {SOURCE_CHECKPOINT_SHA256}. "
            "Refusing to load an unverified checkpoint.")
    actual = _sha256_file(source)
    if actual != SOURCE_CHECKPOINT_SHA256:
        raise RuntimeError(
            f"Source checkpoint SHA256 mismatch at {source}: expected pinned official "
            f"{SOURCE_CHECKPOINT_SHA256}, got {actual}. Refusing unsafe load/allowlisting.")
    return SOURCE_CHECKPOINT_SHA256


def convert_scail2_checkpoint(source: Path | str, destination: Path | str, *,
                              source_sha256: str | None = None) -> dict:
    source, destination = Path(source), Path(destination)
    # Hash-verify before importing torch, entering safe_globals, or loading.
    verified_source_sha256 = _verify_source_checkpoint(source, source_sha256)
    _check_conversion_capacity()
    import torch
    from safetensors.torch import save_file
    try:
        with torch.serialization.safe_globals(_numpy_checkpoint_safe_globals()):
            checkpoint = torch.load(source, map_location="cpu", mmap=True, weights_only=True)
    except Exception as exc:
        raise RuntimeError(
            "Trusted pinned checkpoint could not be loaded safely with weights_only=True and mmap=True. "
            "Refusing unsafe fallback.") from exc
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("module"), dict):
        raise RuntimeError("Pinned checkpoint schema mismatch: expected a top-level 'module' state dict")
    state = checkpoint["module"]
    output, source_tensor_count = _convert_mapped(state)
    del state, checkpoint
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=destination.name + ".tmp.", suffix=".safetensors",
                                     dir=destination.parent)
    os.close(fd)
    try:
        save_file(output, temporary)
        dtypes = _inspect_safetensors(Path(temporary))
        if set(dtypes) != set(output):
            raise RuntimeError("Converted safetensors key set does not match mapped state dict")
        bad = [key for key, dtype in dtypes.items() if "float" in dtype and "bf16" not in dtype
               and "bfloat16" not in dtype]
        if bad:
            raise RuntimeError(f"Converted safetensors contains non-BF16 floating tensors: {bad[:5]}")
        output_size = Path(temporary).stat().st_size
        output_sha = _sha256_file(Path(temporary))
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    manifest = {
        "format": 1,
        "dtype": "bfloat16",
        "source": str(source),
        "source_size": source.stat().st_size,
        "source_sha256": verified_source_sha256,
        "source_tensor_count": source_tensor_count,
        "destination_sha256": output_sha,
        "destination_size": output_size,
        "tensor_count": len(output),
        "mapping": f"official-convert.py@{SOURCE_COMMIT}",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    _write_json(destination.with_name(destination.name + ".manifest.json"), manifest)
    return manifest


def _conversion_manifest_valid(destination: Path) -> dict | None:
    destination = Path(destination)
    manifest_path = destination.with_name(destination.name + ".manifest.json")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("dtype") != "bfloat16" or manifest.get("source_sha256") != SOURCE_CHECKPOINT_SHA256:
            return None
        if destination.stat().st_size != int(manifest.get("destination_size", -1)):
            return None
        expected_sha = manifest.get("destination_sha256")
        if not isinstance(expected_sha, str) or len(expected_sha) != 64:
            return None
        # A same-size file is not necessarily the conversion we produced.
        # Re-hash on reuse so a corrupt/truncated cache is never loaded.
        if _sha256_file(destination) != expected_sha:
            return None
        return manifest
    except (OSError, ValueError, TypeError):
        return None


def _convert_if_needed(source: Path, destination: Path) -> dict:
    manifest = _conversion_manifest_valid(destination)
    if manifest:
        return manifest
    return convert_scail2_checkpoint(source, destination, source_sha256=SOURCE_CHECKPOINT_SHA256)


def _asset_sidecar(path: Path) -> Path:
    return path.with_name(path.name + ".recast-asset.json")


def _asset_size_ok(path: Path, asset: Asset) -> bool:
    try:
        return path.is_file() and path.stat().st_size == asset.size
    except OSError:
        return False


def _asset_cache_valid(path: Path, asset: Asset) -> bool:
    if not _asset_size_ok(path, asset):
        return False
    try:
        sidecar = json.loads(_asset_sidecar(path).read_text(encoding="utf-8"))
        stat = path.stat()
        return (sidecar.get("sha256") == asset.sha256 and sidecar.get("size") == asset.size
                and sidecar.get("mtime_ns") == stat.st_mtime_ns
                and sidecar.get("revision") == asset.revision)
    except (OSError, ValueError, TypeError):
        return False


def _verify_downloaded(path: Path, asset: Asset, *, force_hash: bool = False) -> None:
    if not _asset_size_ok(path, asset):
        actual = path.stat().st_size if path.exists() else "missing"
        raise RuntimeError(f"{asset.relative_path} size mismatch: expected {asset.size}, got {actual}")
    if not force_hash and _asset_cache_valid(path, asset):
        return
    actual_sha = _verify_hash(path, asset.sha256, asset.relative_path)
    stat = path.stat()
    _write_json(_asset_sidecar(path), {
        "sha256": actual_sha, "size": asset.size, "mtime_ns": stat.st_mtime_ns,
        "repo_id": asset.repo_id, "revision": asset.revision, "filename": asset.filename,
    })


def _raise_download_error(repo_id: str, filename: str, exc: Exception, *,
                          gated: bool = False, token: str | None = None) -> None:
    message = str(exc)
    if token:
        message = message.replace(token, "<redacted>")
    auth = gated or any(text in message.lower() for text in ("401", "403", "gated", "access"))
    if auth:
        raise PermissionError(
            f"Cannot download gated {repo_id}/{filename}. Open https://huggingface.co/facebook/sam3, "
            "request/accept access, then supply the HF token through Colab userdata/Secrets. "
            "The token is never persisted or logged.") from None
    raise RuntimeError(f"Could not download {repo_id}/{filename} at pinned revision: {message}") from None


def _download_sam3_mirror(url: str, destination: Path, license_acknowledgement: str) -> Path:
    """Download an explicitly supplied SAM3 mirror with pinned byte identity.

    This is not an auth bypass: callers must explicitly name the public mirror
    and acknowledge its license.  The file must match the official pinned size
    and SHA256 before it is atomically exposed at the SAM3 path.
    """
    if not isinstance(license_acknowledgement, str) or not license_acknowledgement.strip():
        raise RuntimeError("An explicit SAM3 mirror requires a verified license acknowledgement")
    parsed = urlparse(str(url))
    if parsed.scheme != "https" or not parsed.netloc:
        raise RuntimeError("SAM3 mirror URL must be an absolute https:// URL")
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if _asset_cache_valid(destination, SAM3_ASSET):
        return destination
    fd, temporary = tempfile.mkstemp(prefix=destination.name + ".tmp.", dir=destination.parent)
    os.close(fd)
    try:
        _download_file(str(url), Path(temporary), SAM3_ASSET.size, SAM3_SHA256)
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    stat = destination.stat()
    # Keep the official identity fields so the normal asset cache can reuse
    # this byte-identical file; mirror provenance is recorded separately.
    _write_json(_asset_sidecar(destination), {
        "sha256": SAM3_SHA256, "size": SAM3_ASSET.size, "mtime_ns": stat.st_mtime_ns,
        "repo_id": SAM3_ASSET.repo_id, "revision": SAM3_ASSET.revision,
        "filename": SAM3_ASSET.filename,
        "mirror_url": str(url),
        "mirror_license_acknowledgement": license_acknowledgement.strip(),
        "source_url": str(url),
    })
    return destination


def _download_asset(asset: Asset, root_dir: Path, token: str | None = None, *, force_hash: bool = False) -> Path:
    root_dir = Path(root_dir)
    path = root_dir / asset.relative_path
    if _asset_cache_valid(path, asset) and not force_hash:
        return path
    if _asset_size_ok(path, asset):
        # A forced hash check must actually re-hash an existing file, not trust
        # metadata from a previous run (used for the executable LoRA weight).
        _verify_downloaded(path, asset, force_hash=True)
        return path
    root_dir.mkdir(parents=True, exist_ok=True)
    try:
        hf_hub_download = importlib.import_module("huggingface_hub").hf_hub_download
        returned = Path(hf_hub_download(repo_id=asset.repo_id, filename=asset.filename,
                                        revision=asset.revision, local_dir=str(root_dir),
                                        token=token))
    except Exception as exc:
        _raise_download_error(asset.repo_id, asset.filename, exc,
                              gated=(asset.repo_id == SAM3_REPO_ID), token=token)
        raise AssertionError("unreachable")
    if returned.resolve() != path.resolve():
        raise RuntimeError(f"Unexpected HF download location: {returned}; expected {path}")
    _verify_downloaded(path, asset, force_hash=force_hash)
    return path


def _disk_usage_free(path: Path) -> int:
    candidate = Path(path).resolve()
    while not candidate.exists() and candidate != candidate.parent:
        candidate = candidate.parent
    return shutil.disk_usage(candidate)[2]


def _missing_bytes(assets: Iterable[Asset], root: Path) -> int:
    return sum(asset.size for asset in assets if not _asset_size_ok(Path(root) / asset.relative_path, asset))


def _disk_requirements(model_dir: Path, fast_dir: Path, *, include_sam3: bool = True) -> tuple[int, int]:
    model_dir, fast_dir = Path(model_dir), Path(fast_dir)
    converted = _conversion_manifest_valid(model_dir / "SCAIL-2.safetensors")
    model_required = _missing_bytes(WAN_ASSETS, model_dir / "SCAIL-2")
    if include_sam3:
        model_required += _missing_bytes((SAM3_ASSET,), model_dir / "SAM3")
    if not converted:
        model_required += CONVERTED_ESTIMATE_BYTES
        model_required += _missing_bytes((SOURCE_ASSET,), model_dir / "SCAIL-2")
    fast_required = _missing_bytes((FAST_LORA_ASSET,), fast_dir)
    return model_required, fast_required


def _check_disk_capacity(model_dir: Path, fast_dir: Path, *, include_sam3: bool = True) -> None:
    model_required, fast_required = _disk_requirements(model_dir, fast_dir, include_sam3=include_sam3)
    margin = int(DISK_MARGIN_GIB * 2**30)
    for label, path, required in (("model/cache", model_dir, model_required),
                                  ("fast adapter", fast_dir, fast_required)):
        if required <= 0:
            continue
        free = _disk_usage_free(Path(path))
        if free < required + margin:
            raise RuntimeError(
                f"Runtime capacity guard ({label}): need {required / 2**30:.2f} GiB for missing pinned "
                f"assets plus {DISK_MARGIN_GIB:.0f} GiB safety margin; only {free / 2**30:.2f} GiB free. "
                f"Full pinned setup peak is {DISK_PEAK_GIB:.3f} GiB; required with margin is "
                f"{DISK_REQUIRED_GIB:.3f} GiB. No download was started.")
    # Fail before the first giant request even when the per-root split is opaque.
    if model_required and _disk_usage_free(model_dir) < model_required + margin:
        raise RuntimeError(
            f"Runtime capacity guard: full peak is {DISK_PEAK_GIB:.3f} GiB and required with margin is "
            f"{DISK_REQUIRED_GIB:.3f} GiB; no download started.")


def download_weights(model_dir: Path, fast_dir: Path, token: str | None = None, *,
                     include_sam3: bool = True, sam3_mirror_url: str | None = None,
                     sam3_mirror_license: str | None = None) -> dict:
    """Download public WAN/LoRA assets and convert the official source checkpoint.

    ``include_sam3=False`` is an explicit WAN-only smoke path for inference
    driven by caller-provided masks.  It does not bypass SAM3 authentication:
    the gated asset is simply not requested.  Default setup always requires it.
    """
    model_dir, fast_dir = Path(model_dir), Path(fast_dir)
    if include_sam3 and sam3_mirror_url and not (sam3_mirror_license or "").strip():
        raise RuntimeError(
            "Explicit SAM3 mirror use requires sam3_mirror_license with the verified license name/URL")
    _check_disk_capacity(model_dir, fast_dir, include_sam3=include_sam3)
    ckpt_dir = model_dir / "SCAIL-2"
    sam3_dir = model_dir / "SAM3"
    scail_path = model_dir / "SCAIL-2.safetensors"
    for directory in (ckpt_dir, sam3_dir, fast_dir):
        directory.mkdir(parents=True, exist_ok=True)

    # Gated SAM3 is checked first so a denied token never costs a WAN download.
    if include_sam3:
        if sam3_mirror_url:
            _download_sam3_mirror(sam3_mirror_url, sam3_dir / SAM3_FILENAME,
                                  sam3_mirror_license or "")
        else:
            _download_asset(SAM3_ASSET, sam3_dir, token)
    _download_asset(FAST_LORA_ASSET, fast_dir, token, force_hash=True)
    small_wan = [asset for asset in WAN_ASSETS if "models_t5_umt5" not in asset.relative_path]
    for asset in small_wan:
        _download_asset(asset, ckpt_dir, token)
    t5_asset = next(asset for asset in WAN_ASSETS if "models_t5_umt5" in asset.relative_path)
    _download_asset(t5_asset, ckpt_dir, token)
    manifest = _conversion_manifest_valid(scail_path)
    if manifest is None:
        source_path = _download_asset(SOURCE_ASSET, ckpt_dir, token)
        manifest = _convert_if_needed(source_path, scail_path)
    missing_tokenizer = [name for name in T5_TOKENIZER_FILES if not (ckpt_dir / name).is_file()]
    if missing_tokenizer:
        raise RuntimeError(f"T5 tokenizer assets are incomplete: {missing_tokenizer}")
    return {
        "ckpt_dir": ckpt_dir,
        "scail_path": scail_path,
        "lora_path": fast_dir / FAST_LORA_FILENAME,
        "sam3_path": sam3_dir / SAM3_FILENAME if include_sam3 else None,
        "sam3_status": ("explicit_mirror_verified" if sam3_mirror_url
                        else "downloaded") if include_sam3 else "skipped_gated_wan_only",
        "sam3_source_url": sam3_mirror_url if include_sam3 else None,
        "sam3_mirror_license": sam3_mirror_license if include_sam3 and sam3_mirror_url else None,
        "source_checkpoint": ckpt_dir / SOURCE_CHECKPOINT_REL,
        "t5_tokenizer_dir": ckpt_dir / "umt5-xxl",
        "scail_sha256": manifest.get("destination_sha256"),
        "scail_size": manifest.get("destination_size"),
        "lora_sha256": FAST_LORA_SHA256,
        "sam3_sha256": SAM3_SHA256,
    }


def _torch_environment() -> dict:
    try:
        import torch
    except Exception as exc:
        raise RuntimeError("CUDA torch is missing; use bootstrap_runtime() and do not install CPU torch") from exc
    version = getattr(torch, "__version__", "")
    if not _version_at_least(version, (2, 4, 0)):
        raise RuntimeError(f"torch>=2.4 is required (found {version}); refusing to replace Colab CUDA torch")
    if not torch.cuda.is_available():
        raise RuntimeError("torch reports CUDA unavailable; use the managed A100 runtime")
    import torchvision
    return {
        "torch": version, "torchvision": getattr(torchvision, "__version__", None),
        "cuda": torch.version.cuda, "cxx11_abi": bool(torch._C._GLIBCXX_USE_CXX11_ABI),
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
    }


def _flash_wheel_filename(torch_info: dict) -> str:
    py_info = str(torch_info.get("python") or f"{sys.version_info.major}.{sys.version_info.minor}")
    py = "cp" + py_info.replace(".", "")
    torch_version = _version_tuple(torch_info.get("torch"))
    cuda = str(torch_info.get("cuda") or "")
    if len(torch_version) < 2 or not cuda.startswith("12"):
        raise RuntimeError(f"No official flash-attn wheel for torch {torch_info.get('torch')} CUDA {cuda}")
    if (torch_version[0], torch_version[1]) not in ((2, 4), (2, 5), (2, 6), (2, 7), (2, 8)):
        raise RuntimeError(f"No official prebuilt flash-attn wheel for torch {torch_version[0]}.{torch_version[1]}; "
                           "use Python 3.12 with torch 2.8/cu128")
    if py not in ("cp310", "cp311", "cp312"):
        raise RuntimeError(f"No official prebuilt flash-attn wheel for {py}")
    abi = "TRUE" if torch_info.get("cxx11_abi") else "FALSE"
    return (f"flash_attn-{FLASH_ATTN_VERSION}+cu12torch{torch_version[0]}.{torch_version[1]}"
            f"cxx11abi{abi}-{py}-{py}-linux_x86_64.whl")


def _flash_wheel_info(torch_info: dict) -> dict:
    filename = _flash_wheel_filename(torch_info)
    try:
        with urlopen(Request(FLASH_ATTN_RELEASE_API, headers={"User-Agent": "recast-kit"}), timeout=30) as response:
            release = json.load(response)
    except Exception as exc:
        raise RuntimeError("Could not query the pinned official flash-attn wheel release") from exc
    asset = next((a for a in release.get("assets", []) if a.get("name") == filename), None)
    if not asset:
        raise RuntimeError(f"No pinned official flash-attn wheel named {filename}")
    return {"name": filename, "url": asset["browser_download_url"], "size": asset.get("size"),
            "sha256": (asset.get("digest") or "").removeprefix("sha256:")}


def _download_file(url: str, destination: Path, expected_size: int | None = None,
                   expected_sha256: str | None = None) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    size = 0
    with urlopen(Request(url, headers={"User-Agent": "recast-kit"}), timeout=120) as response, \
         destination.open("wb") as handle:
        while True:
            chunk = response.read(4 * 1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            digest.update(chunk)
            handle.write(chunk)
    if expected_size is not None and size != expected_size:
        raise RuntimeError(f"Downloaded wheel size mismatch: expected {expected_size}, got {size}")
    if expected_sha256 and digest.hexdigest() != expected_sha256:
        raise RuntimeError("Downloaded wheel SHA256 mismatch")
    return destination


def _install_flash_attn(torch_info: dict, report_dir: Path, *, python: Path | str | None = None,
                        info: dict | None = None) -> dict:
    info = info or _flash_wheel_info(torch_info)
    wheel_path = Path(report_dir) / "wheels" / info["name"]
    if not wheel_path.is_file() or (info.get("sha256") and _sha256_file(wheel_path) != info["sha256"]):
        _download_file(info["url"], wheel_path, info.get("size"), info.get("sha256"))
    interpreter = str(python) if python is not None else sys.executable
    uv = shutil.which("uv")
    if uv:
        command = [uv, "pip", "install", "--python", interpreter, "--no-deps",
                   "--force-reinstall", str(wheel_path)]
    else:
        command = [interpreter, "-m", "pip", "install", "--no-input", "--no-deps",
                   "--force-reinstall", str(wheel_path)]
    _checked(command, timeout=900)
    return {**info, "path": str(wheel_path)}


def install_dependencies(repo: Path, report_dir: Path) -> None:
    repo, report_dir = Path(repo), Path(report_dir)
    if not (repo / "wan").is_dir():
        raise RuntimeError(f"Pinned WAN checkout missing at {repo}; run setup_sources() first")
    report_dir.mkdir(parents=True, exist_ok=True)
    torch_info = _torch_environment()
    flash_plan = _flash_wheel_info(torch_info)
    specs = [f"{name}=={version}" for name, version in DEPENDENCY_PINS.items()]
    specs += list(EXTRA_REQUIREMENTS)
    audit = {
        "schema": 1, "source_commit": SOURCE_COMMIT, "source_pin": SOURCE_COMMIT,
        "python": platform.python_version(), "torch": torch_info,
        "installed_before": {name: _package_version(name) for name in _REQUIRED_PACKAGES + ("flash-attn",)},
        "planned_packages": specs, "extra_requirements": list(EXTRA_REQUIREMENTS),
        "preserved": ["torch", "torchvision"], "cpu_torch_replacement": False,
        "excluded_pose_stack": list(_EXCLUDED_POSE_STACK),
        "flash_attn_wheel": flash_plan, "network_order": "SAM3 gated check precedes WAN downloads",
    }
    audit_path = report_dir / "runtime_dependency_audit.json"
    _write_json(audit_path, audit)
    constraints = report_dir / "runtime_constraints.txt"
    constraints.write_text(
        f"torch=={torch_info['torch']}\ntorchvision=={torch_info['torchvision']}\n"
        f"numpy=={DEPENDENCY_PINS['numpy']}\n", encoding="utf-8")
    uv = shutil.which("uv")
    if uv:
        command = [uv, "pip", "install", "--python", sys.executable,
                   "--upgrade-strategy", "only-if-needed", "--constraint", str(constraints), *specs]
    else:
        command = [sys.executable, "-m", "pip", "install", "--no-input",
                   "--upgrade-strategy", "only-if-needed", "-c", str(constraints), *specs]
    _checked(command, timeout=3600)
    _install_flash_attn(torch_info, report_dir, info=flash_plan)
    _checked([sys.executable, "-c", "import torch, decord, einops, ultralytics, flash_attn; "
              "assert torch.cuda.is_available()"], timeout=180)
    _write_json(report_dir / "runtime_dependency_report.json", {
        **audit, "installed_after": {name: _package_version(name) for name in _REQUIRED_PACKAGES + ("flash-attn",)},
    })


def bootstrap_runtime(venv_dir: Path, report_dir: Path, *, install_flash_attn: bool = True) -> dict:
    venv_dir, report_dir = Path(venv_dir), Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    uv = shutil.which("uv")
    if not uv:
        raise RuntimeError("uv is required; install https://docs.astral.sh/uv/ and run again")
    python = venv_dir / "bin/python"
    if not python.is_file():
        if venv_dir.exists() and any(venv_dir.iterdir()):
            raise RuntimeError(f"{venv_dir} exists but is not a Python venv")
        _checked([uv, "venv", "--python", BOOTSTRAP_PYTHON, str(venv_dir)], timeout=1200)
    version = _python_version(python)
    if version[:2] != (3, 12):
        raise RuntimeError(f"{python} is Python {'.'.join(map(str, version))}; 3.12 is required")
    specs = [f"{name}=={version}" for name, version in DEPENDENCY_PINS.items()]
    specs += list(EXTRA_REQUIREMENTS)
    audit = {
        "schema": 1, "python_required": BOOTSTRAP_PYTHON, "python_actual": ".".join(map(str, version)),
        "pytorch_cu128": {"torch": TORCH_PIN, "torchvision": TORCHVISION_PIN, "index": TORCH_INDEX_CU128},
        "pypi_pins": DEPENDENCY_PINS, "extra_requirements": list(EXTRA_REQUIREMENTS),
        "flash_attn": FLASH_ATTN_VERSION, "cpu_torch_replacement": False,
        "excluded_pose_stack": list(_EXCLUDED_POSE_STACK),
        "source_commit": SOURCE_COMMIT, "network_order": "SAM3 gated check precedes WAN downloads",
    }
    _write_json(report_dir / "bootstrap_audit.json", audit)
    _checked([uv, "pip", "install", "--python", str(python), "--index-url", TORCH_INDEX_CU128,
              f"torch=={TORCH_PIN}", f"torchvision=={TORCHVISION_PIN}"], timeout=2400)
    constraints = report_dir / "bootstrap_constraints.txt"
    constraints.write_text(
        f"torch=={TORCH_PIN}\ntorchvision=={TORCHVISION_PIN}\n"
        f"numpy=={DEPENDENCY_PINS['numpy']}\n", encoding="utf-8")
    _checked([uv, "pip", "install", "--python", str(python), "--index-url", "https://pypi.org/simple",
              "--constraint", str(constraints), *specs], timeout=3600)
    flash = None
    if install_flash_attn:
        # Run the selector in the isolated venv so torch/CUDA/ABI are the installed ones.
        code = ("import json,torch;print(json.dumps({'torch':torch.__version__,"
                "'cuda':torch.version.cuda,'cxx11_abi':bool(torch._C._GLIBCXX_USE_CXX11_ABI)}))")
        result = _run_command([str(python), "-c", code], timeout=120)
        if result.returncode:
            raise RuntimeError(f"Could not inspect isolated torch: {result.stderr[-2000:]}")
        info = json.loads(result.stdout.strip().splitlines()[-1])
        info["python"] = f"{version[0]}.{version[1]}"
        flash = _install_flash_attn(info, report_dir, python=python)
    _checked([str(python), "-c", "import torch, decord, einops, ultralytics, flash_attn; "
              "assert torch.cuda.is_available()"], timeout=180)
    return {"venv": str(venv_dir), "python": str(python),
            "torch": TORCH_PIN, "torchvision": TORCHVISION_PIN,
            "flash_attn": flash, "audit": str(report_dir / "bootstrap_audit.json")}


def _python_version(python: Path | str) -> tuple[int, int, int]:
    result = _run_command([str(python), "-c",
                           "import sys,json;print(json.dumps(list(sys.version_info[:3])))"], timeout=30)
    if result.returncode:
        raise RuntimeError(f"Could not run {python}: {result.stderr[-1000:]}")
    return tuple(json.loads(result.stdout.strip().splitlines()[-1]))


def setup_all(repo: Path, cache: Path, report_dir: Path, token: str | None = None, *,
              install: bool = True, apply_compatibility_patch: bool = True,
              include_sam3: bool = True, sam3_mirror_url: str | None = None,
              sam3_mirror_license: str | None = None) -> dict:
    repo, cache, report_dir = Path(repo), Path(cache), Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    report = runtime_probe()
    issues = preflight(report, require_gpu=True, check_packages=False)
    if issues:
        raise RuntimeError("Runtime preflight failed:\n- " + "\n- ".join(issues))
    setup_sources(repo)
    if install:
        install_dependencies(repo, report_dir)
    patched = bool(apply_upstream_compatibility_patch(repo)) if apply_compatibility_patch else False
    paths = download_weights(
        cache, cache / "fast", token=token, include_sam3=include_sam3,
        sam3_mirror_url=sam3_mirror_url, sam3_mirror_license=sam3_mirror_license)
    result = {
        **paths, "repo": repo, "cache": cache,
        "source_commit": SOURCE_COMMIT, "pose_commit": POSE_COMMIT,
        "fast_lora_sha256": FAST_LORA_SHA256,
        "compatibility_patch_applied": patched,
        "memory_plan": {
            "source_checkpoint_gib": SOURCE_CHECKPOINT_SIZE / 2**30,
            "bf16_conversion_gib": CONVERTED_ESTIMATE_BYTES / 2**30,
            "full_disk_peak_gib": round(DISK_PEAK_GIB, 3),
            "full_setup_with_margin_gib": round(DISK_REQUIRED_GIB, 3),
            "runtime_ram_target_gib": RECOMMENDED_RAM_GIB,
            "min_runtime_ram_gib": MIN_RUNTIME_RAM_GIB,
            "min_vram_gib": MIN_VRAM_GIB,
            "loader": "meta BF16 construction + assign=True; freqs rebuilt",
        },
        "preflight": {key: report.get(key) for key in (
            "gpu_name", "vram_gb", "ram_gb", "available_ram_gb", "disk_free_gb", "python")},
        "notes": [
            "T5 tokenizer files are required under umt5-xxl/.",
            "CLIP is visual-only at this pin (return_tokenizer=False); xlm-roberta-large is not downloaded.",
            ("SAM3 is kept under SAM3/ and is checked before large WAN downloads."
             if include_sam3 else
             "SAM3 was explicitly skipped for a WAN-only caller-mask smoke path; no gated access is bypassed."),
            "No MMPose/DWPose/NLF model stack is installed.",
        ],
    }
    _write_json(report_dir / "runtime_setup.json", result)
    return result
