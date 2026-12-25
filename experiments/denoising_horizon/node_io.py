# 用途：节点实验的精确指纹、原子落盘和随机数状态恢复，不修改环境安装目录。
import hashlib
import json
import os
from pathlib import Path
import random

import numpy as np
import torch


def fingerprint(value):
    digest = hashlib.sha256()
    def visit(item):
        if isinstance(item, torch.Tensor):
            item = item.detach().cpu().numpy()
        if isinstance(item, dict):
            digest.update(b"dict")
            for key in sorted(item, key=str):
                visit(str(key)); visit(item[key])
        elif isinstance(item, (tuple, list)):
            digest.update(f"list{len(item)}".encode())
            for entry in item:
                visit(entry)
        elif isinstance(item, np.ndarray):
            digest.update(str((item.shape, item.dtype.str)).encode())
            if item.dtype.hasobject:
                visit(item.tolist())
            else:
                digest.update(item.tobytes())
        elif isinstance(item, np.generic):
            visit(item.item())
        elif item is None or isinstance(item, (str, int, float, bool)):
            digest.update(json.dumps(item, sort_keys=True, allow_nan=False).encode())
        else:
            raise TypeError(f"Cannot fingerprint {type(item)}")
    visit(value)
    return digest.hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_value(value):
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(json_value(value), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def save_torch(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def capture_rng(env):
    rng = env.np_random
    kind = "generator" if hasattr(rng, "bit_generator") else "randomstate"
    state = rng.bit_generator.state if kind == "generator" else rng.get_state()
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                env_kind=kind, env_state=state)


def restore_rng(env, state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])
    if state["env_kind"] == "generator":
        env.np_random.bit_generator.state = state["env_state"]
    else:
        env.np_random.set_state(state["env_state"])


class RunLock:
    """OS lock releases on process death, permitting safe restart after interruptions."""
    def __init__(self, directory):
        self.path = Path(directory) / ".run.lock"

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open("a+b")
        if self.path.stat().st_size == 0:
            self.stream.write(b"0"); self.stream.flush()
        self.stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.stream.close()
            raise RuntimeError("This output directory is already running")
        return self

    def __exit__(self, *args):
        self.stream.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(self.stream.fileno(), msvcrt.LK_UNLCK, 1)
        self.stream.close()
