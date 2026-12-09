"""Harden psutil against malformed /proc/<pid> entries on shared hosts.

Some multi-user machines accumulate bogus directories under /proc (e.g.
/proc/2258086 containing ELF binaries instead of process metadata). Ray and
psutil scan all numeric /proc entries during init; without filtering, a single
bad entry crashes ray.init() with IndexError or ValueError.
"""

from __future__ import annotations

import functools
import importlib


def _patch_psutil_module(psutil_mod) -> None:
    _orig_process_init = psutil_mod.Process.__init__

    @functools.wraps(_orig_process_init)
    def _safe_process_init(self, pid=None):
        try:
            _orig_process_init(self, pid)
        except IndexError as err:
            resolved_pid = pid if pid is not None else __import__("os").getpid()
            raise psutil_mod.NoSuchProcess(resolved_pid, msg=str(err)) from err

    psutil_mod.Process.__init__ = _safe_process_init

    try:
        _pslinux = importlib.import_module(f"{psutil_mod.__name__}._pslinux")
    except ImportError:
        return

    _orig_ppid_map = _pslinux.ppid_map

    @functools.wraps(_orig_ppid_map)
    def _safe_ppid_map():
        ret = {}
        procfs_path = _pslinux.get_procfs_path()
        for pid in _pslinux.pids():
            try:
                with _pslinux.open_binary(f"{procfs_path}/{pid}/stat") as f:
                    data = f.read()
            except (FileNotFoundError, ProcessLookupError):
                continue
            except PermissionError:
                continue
            try:
                rpar = data.rfind(b")")
                if rpar == -1:
                    continue
                dset = data[rpar + 2 :].split()
                if len(dset) < 2:
                    continue
                ret[pid] = int(dset[1])
            except (ValueError, IndexError):
                continue
        return ret

    _pslinux.ppid_map = _safe_ppid_map
    if hasattr(psutil_mod, "_ppid_map"):
        psutil_mod._ppid_map = _safe_ppid_map


def apply_psutil_procfs_patch() -> None:
    try:
        import psutil

        _patch_psutil_module(psutil)
    except ImportError:
        pass

    try:
        import ray.thirdparty_files.psutil as ray_psutil

        _patch_psutil_module(ray_psutil)
    except ImportError:
        pass
