"""Internal port of the qualified compact-partial raw block prototype.

Ported from tools/current_revision/dense_split_compact.py and the integer/layout
helpers in dense_split.py. raw_block_split.cl retains the frozen compact kernel
bytes. This is an internal integration of that implementation, not a new
algorithm: candidate order, partitioning and fixed-order reduction are retained.

Importing this module needs only NumPy and the standard library. OpenCL is loaded
only when RawBlockSplitAPI is constructed with an existing native API object.
"""
from __future__ import annotations

import hashlib
import inspect
from pathlib import Path
import re
import shlex
import time
import numpy as np

PARTIAL_LIMIT_BYTES = 128 * 1024**2
EXPLICIT_BUFFER_LIMIT_BYTES = 512 * 1024**2


def validate_full_faddeeva_build(options, header_source):
    """Conservatively recognize explicit zero or the bound header's default.

    This checks the supported macro contract, not arbitrary C preprocessing.
    Nonliteral macro values and ambiguous definitions require rejection rather
    than guessing. The accepted default can be top-level or in GAAS_HPP only.
    """
    macro = "GAAS_FADDEEVA_FAR_WING_SHORTCUT"
    if not isinstance(options, str) or not isinstance(header_source, str):
        raise ValueError("Build options and bound header must be text")
    relaxed = ("-cl-finite-math-only", "-cl-fast-relaxed-math",
               "-cl-unsafe-math-optimizations", "-cl-mad-enable")
    if any(flag in options for flag in relaxed):
        raise ValueError("Block-split requires strict floating-point build options")
    try:
        tokens = shlex.split(options, posix=True)
    except ValueError as exc:
        raise ValueError("Ambiguous OpenCL build-option quoting") from exc
    definitions = 0
    header_guard_overridden = False
    index = 0
    while index < len(tokens):
        token = tokens[index]
        kind, definition = None, None
        if token in ("-D", "-U"):
            kind = token
            index += 1
            if index >= len(tokens):
                raise ValueError("Bare macro build option")
            definition = tokens[index]
        elif token.startswith(("-D", "-U")):
            kind, definition = token[:2], token[2:]
        if definition is not None:
            name = re.match(r"[A-Za-z_]\w*", definition)
            if name and name.group() == "GAAS_HPP":
                header_guard_overridden = True
            if name and name.group() == macro:
                if kind != "-D" or definition != macro + "=0":
                    raise ValueError("Block-split requires unambiguous shortcut=0 definitions")
                definitions += 1
            elif macro in definition:
                raise ValueError("Ambiguous shortcut macro build option")
        elif macro in token:
            raise ValueError("Unrecognized shortcut macro build option")
        index += 1
    if definitions:
        return {"basis": "explicit_zero", "explicit_definitions": definitions}

    # Comments cannot qualify a header. Keep line boundaries when stripping
    # them so a directive cannot be synthesized from separate original lines.
    clean = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group().count("\n"),
                   header_source, flags=re.DOTALL)
    clean = re.sub(r"//[^\n]*", "", clean)
    clean = clean.replace("\r\n", "\n")
    macro_directives = re.findall(r"(?m)^[ \t]*#[ \t]*(?:define|undef)[ \t]+"
                                  + macro + r"\b[^\n]*", clean)
    block = re.search(r"(?m)^[ \t]*#[ \t]*ifndef[ \t]+" + macro + r"[ \t]*\n"
                      r"[ \t\n]*#[ \t]*define[ \t]+" + macro + r"[ \t]+0[ \t]*\n"
                      r"[ \t\n]*#[ \t]*endif\b[ \t]*(?:\n|$)", clean)
    if len(macro_directives) != 1 or block is None:
        raise ValueError("Bound Gaas.h does not declare the unique guarded shortcut default 0")
    # A zero-looking block inside #if 0 or another conditional is insufficient.
    stack = []
    for directive in re.finditer(r"(?m)^[ \t]*#[ \t]*(if|ifdef|ifndef|elif|else|endif)\b([^\n]*)", clean[:block.start()]):
        kind, body = directive.group(1), directive.group(2).strip()
        if kind in ("if", "ifdef", "ifndef"):
            stack.append((kind, body))
        elif kind in ("elif", "else"):
            if not stack:
                raise ValueError("Malformed conditional before shortcut default")
            stack[-1] = (kind, body)
        elif not stack:
            raise ValueError("Malformed conditional before shortcut default")
        else:
            stack.pop()
    if stack not in ([], [("ifndef", "GAAS_HPP")]):
        raise ValueError("Conditional shortcut default cannot establish full Faddeeva")
    if stack and header_guard_overridden:
        raise ValueError("Overridden Gaas.h guard cannot establish the shortcut default")
    return {"basis": "bound_header_default_zero", "explicit_definitions": 0}


def _positive_int(value, name, *, zero=False):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < (0 if zero else 1):
        raise ValueError(f"{name} must be an {'nonnegative' if zero else 'positive'} integer")
    return int(value)


def _build_logical_task_layout(block_offsets, candidate_limit=256, dense_threshold=1024):
    """Split each selected CSR block into contiguous, exhaustive intervals.

    Blocks with <= threshold candidates have one task; heavier blocks have
    ceil(count/limit) tasks. Every block, including an empty block, has a task
    so its output is initialized. A threshold of zero splits all eligible
    blocks; counts <= limit naturally still need just one task.
    """
    limit = _positive_int(candidate_limit, "candidate_limit")
    threshold = _positive_int(dense_threshold, "dense_threshold", zero=True)
    offsets = np.asarray(block_offsets)
    if offsets.ndim != 1 or offsets.size < 2 or offsets.dtype.kind not in "iu":
        raise ValueError("block_offsets must be a one-dimensional integer CSR array")
    if offsets[0] != 0 or np.any(offsets[1:] < offsets[:-1]) or offsets[-1] > np.iinfo(np.int32).max:
        raise ValueError("block_offsets must start at zero, increase, and fit int32")
    counts = np.diff(offsets.astype(np.int64))
    task_counts = np.where(counts > threshold, np.maximum(1, (counts + limit - 1)//limit), 1)
    task_offsets = np.concatenate(([0], np.cumsum(task_counts, dtype=np.int64)))
    if task_offsets[-1] > np.iinfo(np.int32).max:
        raise MemoryError("Task offsets exceed OpenCL int32 capacity")
    if int(task_offsets[-1]) * 48 > PARTIAL_LIMIT_BYTES:
        raise MemoryError("Task topology exceeds the bounded host-memory allowance")
    blocks = np.repeat(np.arange(counts.size, dtype=np.int32), task_counts)
    local_task = np.arange(blocks.size, dtype=np.int64) - np.repeat(task_offsets[:-1], task_counts)
    starts = offsets[blocks].astype(np.int64) + local_task * limit
    ends = np.minimum(starts + limit, offsets[blocks + 1])
    unsplit = task_counts[blocks] == 1
    starts[unsplit] = offsets[blocks[unsplit]]
    ends[unsplit] = offsets[blocks[unsplit] + 1]
    return dict(task_blocks=np.ascontiguousarray(blocks), task_starts=np.ascontiguousarray(starts, dtype=np.int32),
                task_ends=np.ascontiguousarray(ends, dtype=np.int32),
                block_task_offsets=np.ascontiguousarray(task_offsets, dtype=np.int32),
                split_block_ids=np.ascontiguousarray(np.flatnonzero(task_counts > 1), dtype=np.int32))



def _bounded_int(value, name, *, zero=False):
    result = _positive_int(value, name, zero=zero)
    if result > np.iinfo(np.int32).max:
        raise ValueError(f"{name} exceeds OpenCL int32 capacity")
    return result


def _compact_counts(block_offsets, candidate_limit, dense_threshold):
    limit = _bounded_int(candidate_limit, "candidate_limit")
    threshold = _bounded_int(dense_threshold, "dense_threshold", zero=True)
    offsets = np.asarray(block_offsets)
    if offsets.ndim != 1 or offsets.size < 2 or offsets.dtype.kind not in "iu":
        raise ValueError("block_offsets must be a one-dimensional integer CSR array")
    if (offsets[0] != 0 or np.any(offsets[1:] < offsets[:-1])
            or offsets[-1] > np.iinfo(np.int32).max
            or offsets.size - 1 > np.iinfo(np.int32).max):
        raise ValueError("block_offsets must start at zero, increase, and fit int32")
    counts = np.diff(offsets.astype(np.int64))
    tasks = np.where(counts > threshold, np.maximum(1, (counts + limit - 1)//limit), 1)
    logical_tasks = int(tasks.sum())
    if logical_tasks > np.iinfo(np.int32).max:
        raise MemoryError("Task offsets exceed OpenCL int32 capacity")
    if logical_tasks * 48 > PARTIAL_LIMIT_BYTES:
        raise MemoryError("Task topology exceeds the unchanged host-memory allowance")
    partial_counts = np.where(tasks > 1, tasks, 0)
    partial_offsets = np.concatenate(([0], np.cumsum(partial_counts, dtype=np.int64)))
    if partial_offsets[-1] > np.iinfo(np.int32).max:
        raise MemoryError("Partial slot offsets exceed OpenCL int32 capacity")
    return offsets, tasks, partial_offsets


def compact_task_requirements(block_offsets, candidate_limit=256, dense_threshold=1024,
                              *, block_size=256):
    """CPU-only storage preflight before allocating repeated task arrays.

    Logical tasks, candidate partitions and thresholds are unchanged. Only
    tasks belonging to blocks with more than one task occupy partial slots.
    The eight-byte dummy for a zero-split case matches the original adapter.
    """
    block_size = _bounded_int(block_size, "block_size")
    if block_size > 256:
        raise ValueError("block_size must not exceed the original block limit 256")
    _, tasks, partial_offsets = _compact_counts(block_offsets, candidate_limit, dense_threshold)
    partial_tasks = int(partial_offsets[-1])
    partial_bytes = max(8, partial_tasks * block_size * 8)
    if partial_bytes > PARTIAL_LIMIT_BYTES:
        raise MemoryError("Compact partial spectra exceed the unchanged 128 MiB allowance")
    return dict(task_count=int(tasks.sum()), partial_task_count=partial_tasks,
                split_block_count=int(np.count_nonzero(tasks > 1)),
                temporary_partial_bytes=partial_bytes,
                block_partial_offsets=np.ascontiguousarray(partial_offsets, dtype=np.int32))


def build_task_layout(block_offsets, candidate_limit=256, dense_threshold=1024, *, block_size=256):
    """Retain original task order and add compact per-block partial offsets."""
    requirement = compact_task_requirements(block_offsets, candidate_limit, dense_threshold,
                                           block_size=block_size)
    layout = _build_logical_task_layout(block_offsets, candidate_limit, dense_threshold)
    layout["block_partial_offsets"] = requirement["block_partial_offsets"]
    return layout


def check_buffer_limits(*, partial_bytes, input_bytes, grid_bytes,
                        device_global_memory, device_max_allocation):
    """Check explicit payload limits without allocating device buffers.

    Caller additionally checks each individual input buffer against the device
    allocation limit. This estimate excludes driver/program and host memory.
    """
    for name, value in (("partial_bytes", partial_bytes), ("input_bytes", input_bytes),
                        ("grid_bytes", grid_bytes), ("device_global_memory", device_global_memory),
                        ("device_max_allocation", device_max_allocation)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if partial_bytes < 8 or device_global_memory < 1 or device_max_allocation < 1:
        raise ValueError("Invalid dummy partial or device capacity")
    if partial_bytes > min(PARTIAL_LIMIT_BYTES, device_max_allocation, device_global_memory//4):
        raise MemoryError("Compact partial spectra exceed the declared bounded buffer allowance")
    if grid_bytes > device_max_allocation:
        raise MemoryError("A grid/output buffer exceeds device allocation capacity")
    total = int(input_bytes) + int(partial_bytes) + 2*int(grid_bytes)
    if total > min(EXPLICIT_BUFFER_LIMIT_BYTES, device_global_memory//2):
        raise MemoryError("Explicit buffers exceed the unchanged 512 MiB/device-half allowance")
    return total


class RawBlockSplitAPI:
    """Explicit bounded split backend around an existing native GAAS API object."""

    def __init__(self, api):
        import pyopencl as cl
        self.cl, self.api = cl, api
        self._cache_key, self._cache = None, None
        source_dir = Path(inspect.getfile(type(api))).resolve().parent
        extension = Path(__file__).resolve().with_suffix(".cl")
        base = source_dir / "Gaas.c"
        helpers = api._raw_grid_buffers.__func__.__globals__
        source_paths = {Path(__file__).resolve(),
                        Path(inspect.getfile(type(api))).resolve(), base, source_dir / "Gaas.h",
                        source_dir / "clComplex.h", extension}
        for name in ("canonical_wavenumber_grid", "line_window_indices"):
            function = helpers.get(name)
            location = inspect.getsourcefile(function) if function is not None else None
            if location is None:
                raise ValueError(f"Cannot bind native grid/support source helper: {name}")
            source_paths.add(Path(location).resolve())
        self.sources = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(source_paths)}
        self._source_fingerprint = tuple(sorted(self.sources.items()))
        self.baseline_build_options = api.prg.get_build_info(api.ctx.devices[0], cl.program_build_info.OPTIONS)
        header_source = (source_dir / "Gaas.h").read_text(encoding="utf-8")
        self.baseline_faddeeva_contract = validate_full_faddeeva_build(
            self.baseline_build_options, header_source)
        # CL_PROGRAM_BUILD_OPTIONS may lose quoting around PyOpenCL's injected
        # include path. Do not replay that diagnostic string as a command line.
        self.build_arguments = ['-I', '"' + source_dir.as_posix() + '"', '-w',
                                '-DGAAS_FADDEEVA_FAR_WING_SHORTCUT=0']
        started = time.perf_counter()
        self.program = cl.Program(api.ctx, base.read_text(encoding="utf-8") + "\n" + extension.read_text(encoding="utf-8"))
        self.program.build(options=self.build_arguments)
        self.build_options = self.program.get_build_info(api.ctx.devices[0], cl.program_build_info.OPTIONS)
        self.faddeeva_contract = validate_full_faddeeva_build(self.build_options, header_source)
        self.partial_kernel = self.program.raw_dense_split_compact_partial
        self.reduce_kernel = self.program.raw_dense_split_compact_reduce
        self.compile_wall_s = time.perf_counter() - started

    def clear_metadata_cache(self):
        self._cache_key, self._cache = None, None

    def compute(self, features, start, step, end, *, candidate_limit=256, dense_threshold=1024,
                block_size=256, wing_mode="relative", wing_halfwidth_mult=50., wing_abs_cm=50.,
                use_metadata_cache=True, use_grid_cache=True):
        """Return (actual canonical grid, tau, timing/geometry metadata).

        Host metadata is content-checked on every call. All feature/task buffers
        are uploaded each time, matching transient block execution. Compilation
        belongs to construction and is reported independently, never hidden in
        claimed application initialization costs.
        """
        begun = time.perf_counter()
        api, cl = self.api, self.cl
        b = _bounded_int(block_size, "block_size")
        limit = _bounded_int(candidate_limit, "candidate_limit")
        threshold = _bounded_int(dense_threshold, "dense_threshold", zero=True)
        if b > 256:
            raise ValueError("block_size must not exceed the original block limit 256")
        for kernel in (self.partial_kernel, self.reduce_kernel):
            if b > kernel.get_work_group_info(cl.kernel_work_group_info.WORK_GROUP_SIZE, api.ctx.devices[0]):
                raise ValueError("block_size exceeds compiled device kernel capability")
        data = np.asarray(features)
        expected = np.dtype(api.getVoigtRawStructDatatype())
        if data.ndim != 1 or data.dtype != expected:
            raise ValueError("Features must use the native one-dimensional float64 raw record dtype")
        if data.size > np.iinfo(np.int32).max:
            raise ValueError("Feature count exceeds native int32 indexing")
        if any(not np.all(np.isfinite(data[name])) for name in expected.names):
            raise ValueError("Prepared features must be finite")
        if np.any(data['integratedArea'] < 0) or np.any(data['gammaD'] <= 0) or np.any(data['gamma0'] < 0):
            raise ValueError("Invalid prepared areas or HWHMs")
        if any(not np.isfinite(v) or v <= 0 for v in (wing_halfwidth_mult, wing_abs_cm)):
            raise ValueError("Support scales must be finite and positive")
        wing_code = api._encode_wing_mode(wing_mode)
        with np.errstate(over='ignore', invalid='ignore'):
            relative = np.maximum(data['gammaD'], data['gamma0']) * wing_halfwidth_mult
            radii = (np.full(data.size, wing_abs_cm) if wing_code == 1 else
                     np.maximum(relative, wing_abs_cm) if wing_code == 2 else relative)
            if (not np.all(np.isfinite(radii)) or
                not np.all(np.isfinite(data['transWavenum']-radii)) or
                not np.all(np.isfinite(data['transWavenum']+radii))):
                raise ValueError("Derived line support exceeds float64 range")
        # Resolve the same module as the actual supplied baseline API.
        grid_fn = api._raw_grid_buffers.__func__.__globals__["canonical_wavenumber_grid"]
        grid = grid_fn(start, end, step)
        if grid.size > np.iinfo(np.int32).max:
            raise ValueError("Grid size exceeds native int32 indexing")
        metadata_begin = time.perf_counter()
        key, key_mode = api._raw_block_metadata_key(data, start, step, grid.size,
            wing_mode, wing_halfwidth_mult, wing_abs_cm, b)
        key = (key, limit, threshold, "compact-partials-v1", self._source_fingerprint)
        hit = bool(use_metadata_cache and key == self._cache_key and self._cache is not None)
        sort_s = window_s = candidate_s = task_s = 0.
        if hit:
            meta, candidates, offsets, layout, stats = self._cache
        else:
            meta = api._raw_window_metadata(data, start, step, grid.size,
                wing_mode, wing_halfwidth_mult, wing_abs_cm, b)
            if not np.isfinite(meta['line_halfwidth_max_cm']):
                raise ValueError("Derived support overflows float64")
            before = time.perf_counter()
            candidates, offsets, total_candidates, maximum, mean = api._raw_block_candidates(
                meta['block_lo'], meta['block_hi'], meta['n_blocks'])
            candidate_s = time.perf_counter() - before
            before = time.perf_counter()
            layout = build_task_layout(offsets, limit, threshold, block_size=b)
            task_s = time.perf_counter() - before
            counts = np.diff(offsets.astype(np.int64))
            stats = dict(total_block_candidates=int(total_candidates), max_block_candidates=int(maximum),
                         mean_block_candidates=float(mean), candidate_count_p95=float(np.percentile(counts, 95)),
                         empty_block_fraction=float(np.mean(counts == 0)))
            sort_s, window_s = meta['sort_s'], meta['window_s']
            if use_metadata_cache:
                self._cache_key, self._cache = key, (meta, candidates, offsets, layout, stats)
        metadata_s = time.perf_counter() - metadata_begin
        task_count, split_count = layout['task_blocks'].size, layout['split_block_ids'].size
        partial_task_count = int(layout['block_partial_offsets'][-1])
        partial_bytes = max(8, partial_task_count * b * 8)
        device = api.ctx.devices[0]
        host_arrays = [meta['features_sorted'], meta['line_window_lo'], meta['line_window_hi'], candidates,
                       layout['task_blocks'], layout['task_starts'], layout['task_ends'],
                       layout['block_task_offsets'], layout['split_block_ids'], layout['block_partial_offsets']]
        estimated_upload = sum(max(a.nbytes, a.dtype.itemsize) for a in host_arrays)
        check_buffer_limits(partial_bytes=partial_bytes, input_bytes=estimated_upload,
            grid_bytes=grid.nbytes, device_global_memory=int(device.global_mem_size),
            device_max_allocation=int(device.max_mem_alloc_size))
        prep_begin = time.perf_counter()
        # The native helper itself has no cache-switch argument. Match the
        # native block entrypoint: bypass without replacing its cached buffers.
        if use_grid_cache:
            grid_g, output_g, grid_hit = api._raw_grid_buffers(grid, start, step)
        else:
            grid_g = cl.Buffer(api.ctx, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR,
                               grid.nbytes, hostbuf=grid)
            output_g = cl.Buffer(api.ctx, cl.mem_flags.WRITE_ONLY, grid.nbytes)
            grid_hit = False
        buffers, upload_bytes = [], 0
        for host in host_arrays:
            value = np.ascontiguousarray(host)
            if value.size == 0:
                value = np.zeros(1, dtype=value.dtype)
            if value.nbytes > device.max_mem_alloc_size:
                raise MemoryError("An input buffer exceeds device allocation capacity")
            upload_bytes += value.nbytes
            buffers.append(cl.Buffer(api.ctx, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=value))
        partial_g = cl.Buffer(api.ctx, cl.mem_flags.READ_WRITE, partial_bytes)
        api.queue.finish()
        prep_s = time.perf_counter() - prep_begin
        db_g, lo_g, hi_g, candidates_g, blocks_g, starts_g, ends_g, tasks_g, split_g, partial_offsets_g = buffers
        before = time.perf_counter()
        self.partial_kernel(api.queue, (task_count*b,), (b,), grid_g, db_g, lo_g, hi_g, candidates_g,
            blocks_g, starts_g, ends_g, tasks_g, partial_offsets_g, partial_g, output_g, np.int32(grid.size), np.int32(b), np.int32(0))
        api.queue.finish()
        partial_s = time.perf_counter() - before
        before = time.perf_counter()
        if split_count:
            self.reduce_kernel(api.queue, (split_count*b,), (b,), partial_g, partial_offsets_g, split_g,
                output_g, np.int32(grid.size), np.int32(b))
            api.queue.finish()
        reduction_s = time.perf_counter() - before
        before = time.perf_counter()
        output = np.empty_like(grid)
        cl.enqueue_copy(api.queue, output, output_g).wait()
        post_s = time.perf_counter() - before
        if not np.all(np.isfinite(output)):
            raise FloatingPointError("Dense-split output is nonfinite")
        timing = dict(**stats, metadata_cache_hit=hit, metadata_key_mode=key_mode, metadata_s=metadata_s,
            sort_s=sort_s, window_s=window_s, candidate_s=candidate_s, task_partition_s=task_s,
            ocl_prep_s=prep_s, partial_kernel_s=partial_s, reduction_s=reduction_s,
            kernel_s=partial_s+reduction_s, post_s=post_s, grid_cache_hit=grid_hit,
            task_count=int(task_count), split_block_count=int(split_count), n_blocks=int(meta['n_blocks']),
            n_valid_lines=int(meta['n_valid_lines']), total_contributions=int(meta['total_contributions']),
            candidate_limit=limit, dense_threshold=threshold, raw_block_size=b, raw_profile_mode='faddeeva',
            raw_kernel_mode='block_split', raw_implementation='compact-partials-v1',
            raw_split_source_sha256_at_initialization=dict(self.sources),
            raw_split_source_identity_scope='file bytes bound at adapter initialization; not rehashed per call',
            raw_split_build_options=self.build_options,
            raw_split_build_arguments=list(self.build_arguments),
            raw_split_baseline_faddeeva_contract=dict(self.baseline_faddeeva_contract),
            raw_split_faddeeva_contract=dict(self.faddeeva_contract),
            temporary_partial_bytes=partial_bytes,
            partial_task_count=partial_task_count, partial_layout='split-block-prefix-v1',
            partial_offsets_bytes=int(layout['block_partial_offsets'].nbytes),
            logical_uncompacted_partial_bytes=int(task_count)*b*8 if split_count else 8,
            uploaded_input_bytes=int(upload_bytes), explicit_device_buffer_bytes=int(upload_bytes+partial_bytes+2*grid.nbytes),
            block_check_overhead=float(stats['total_block_candidates']*b/meta['total_contributions']) if meta['total_contributions'] else 0.,
            timing_scope='validation, content hashes, task partition, transient upload, both completed kernels, download; excludes construction/compile',
            ocl_total_s=time.perf_counter()-begun)
        return grid, output, timing
