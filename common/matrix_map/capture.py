"""Getting the real tensors out of a model, and proving they are the model's.

    Capture      forward hooks that keep named module outputs
    Audit        assert two tensors agree, and keep by how much they differed
    memmap_npz   one array of an UNCOMPRESSED .npz as a memory map
    npz_row      one sample's row of that array, copied out

Nothing here imports the project. torch is imported lazily, so the drawing half
of the package works without it.
"""
import zipfile

import numpy as np


def dense(t):
    """A nested tensor (the transformer fast path returns one) as a padded one."""
    return t.to_padded_tensor(0.0) if getattr(t, "is_nested", False) else t


def to_np(t):
    """Tensor or array -> numpy, detached and contiguous."""
    if hasattr(t, "detach"):
        return dense(t).detach().cpu().contiguous().numpy()
    return np.asarray(t)


class Capture:
    """Keep the outputs of named modules during a forward pass.

        with Capture({"enc0": net.encoder.layers[0], "norm": net.norm}) as cap:
            with torch.no_grad():
                net(x)
        cap["enc0"]            # torch tensor, detached
        cap.np("enc0")         # numpy

    A module that runs more than once in the pass keeps its LAST output in
    `cap[key]` and every output, in call order, in `cap.calls[key]`.
    """

    def __init__(self, modules):
        self.out, self.calls, self._hooks = {}, {}, []
        for key, module in modules.items():
            self._hooks.append(module.register_forward_hook(self._keep(key)))

    def _keep(self, key):
        def hook(_module, _inputs, output):
            o = output[0] if isinstance(output, tuple) else output
            o = dense(o).detach()
            self.out[key] = o
            self.calls.setdefault(key, []).append(o)
        return hook

    def __getitem__(self, key):
        return self.out[key]

    def __contains__(self, key):
        return key in self.out

    def np(self, key):
        return to_np(self.out[key])

    def close(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class Audit(dict):
    """What was compared against the real pass, and by how much it differed.

        a = Audit(atol=1e-5)
        a.close(recomputed, hooked, "LayerNorm(sum of the addends)")
        a["stage1_runs_once"] = "z (1, 19, 128) for all 11 drugs"   # a plain note
        a.report()

    `close` raises on a shape mismatch or a difference of `atol` or more, so a
    figure built after it cannot show a decomposition the model does not take.
    """

    def __init__(self, atol=1e-5):
        super().__init__()
        self.atol = atol

    def close(self, a, b, name, atol=None):
        a, b = to_np(a), to_np(b)
        atol = self.atol if atol is None else atol
        assert a.shape == b.shape, f"{name}: {a.shape} vs {b.shape}"
        d = float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max()) \
            if a.size else 0.0
        assert d < atol, f"{name}: max |delta| {d:.2e} >= {atol:g}"
        self[name] = d
        return d

    def report(self, out=print, indent="    "):
        width = max((len(k) for k in self), default=0)
        for k, v in self.items():
            out(f"{indent}{k:<{width}s}  {v if isinstance(v, str) else f'{v:.2e}'}")


def memmap_npz(path, name):
    """Memory-map array `name` of an uncompressed .npz (np.savez, not
    savez_compressed), so one sample can be read without loading the cache.

    The .npy header's `fortran_order` is honoured. Ignoring it returns the
    right shape and the wrong numbers for a column-major array: the first
    DrugFusion matrix figures drew another isolate's phenotype labels that way.
    """
    with zipfile.ZipFile(path) as z:
        info = z.getinfo(f"{name}.npy")
    if info.compress_type != zipfile.ZIP_STORED:
        raise ValueError(f"{path} is compressed; {name} cannot be memory-mapped")
    with open(path, "rb") as fh:
        fh.seek(info.header_offset)
        head = fh.read(30)
        fh.seek(info.header_offset + 30 + int.from_bytes(head[26:28], "little")
                + int.from_bytes(head[28:30], "little"))
        version = np.lib.format.read_magic(fh)
        read = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                else np.lib.format.read_array_header_2_0)
        shape, fortran, dtype = read(fh)
        return np.memmap(path, dtype=dtype, mode="r", offset=fh.tell(), shape=shape,
                         order="F" if fortran else "C")


def npz_row(path, name, i):
    """Row `i` of array `name`, as a batch of one, copied into memory."""
    return np.array(memmap_npz(path, name)[i:i + 1])
