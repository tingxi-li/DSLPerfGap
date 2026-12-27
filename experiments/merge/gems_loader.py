"""Run generic operators with their own pinned runtime and tuning configuration."""
from contextlib import contextmanager
from importlib import import_module
from importlib.machinery import ModuleSpec
import os
from pathlib import Path
import sys
from types import ModuleType

from .snapshots import tree


def namespace(name, path):
    """Provide the package path without global aten registration or unrelated ops."""
    mod = ModuleType(name)
    mod.__package__ = name
    mod.__path__ = [str(path)]
    mod.__file__ = str(path / "__init__.py")
    mod.__spec__ = ModuleSpec(name, None, is_package=True)
    mod.__spec__.submodule_search_locations = mod.__path__
    sys.modules[name] = mod
    if "." in name:
        parent, leaf = name.rsplit(".", 1)
        setattr(sys.modules[parent], leaf, mod)
    return mod


class Revision:
    def __init__(self, row, rev, cache):
        self.sha = row[rev]
        self.root = tree(self.sha)
        self.cache = Path(cache).resolve()
        self.cache.mkdir(parents=True, exist_ok=True)
        self.modules = {}
        self.paths = []
        with self.selected(first=True):
            fg = namespace("flag_gems", self.root)
            namespace("flag_gems.ops", self.root / "ops")
            namespace("flag_gems.fused", self.root / "fused")
            for sub in ("mhc", "FLA"):
                namespace("flag_gems.fused."+sub, self.root / "fused" / sub)
            self.runtime = import_module("flag_gems.runtime")
            fg.device = self.runtime.device.name
            fg.vendor_name = self.runtime.device.vendor_name
            fg.backend_info = self.runtime.device
            fg.__version__ = "unknown"
            assert fg.device == "cuda" and fg.vendor_name == "nvidia", (fg.device, fg.vendor_name)
            name = "ops.attention" if row["module"] == "ops.flash_kernel" else row["module"]
            self.mod = import_module("flag_gems." + name)
        self.names = tuple(self.modules)

    @contextmanager
    def selected(self, first=False):
        cache = os.environ.get("FLAGGEMS_CACHE_DIR")
        os.environ["FLAGGEMS_CACHE_DIR"] = str(self.cache)
        original = sys.path[:]
        sys.path[:0] = self.paths
        assert "flag_gems" not in sys.modules
        sys.modules.update(self.modules)
        init = set(sys.modules)
        try:
            yield
        finally:
            if first:
                self.paths = [p for p in sys.path if p not in original]
            sys.path[:] = original
            for key in set(sys.modules) - init:
                mod = sys.modules.get(key)
                source = str(getattr(mod, "__file__", ""))
                if (key.split(".")[0] == "flag_gems" or source.startswith(str(self.root))
                        or source.startswith(str(self.cache))):
                    self.modules[key] = mod
            for key in self.modules:
                sys.modules.pop(key, None)
            if cache is not None:
                os.environ["FLAGGEMS_CACHE_DIR"] = cache
            else:
                del os.environ["FLAGGEMS_CACHE_DIR"]
