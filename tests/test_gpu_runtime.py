"""CPU mocks for context caching, invalidation, startup and timing boundaries."""
from contextlib import contextmanager
from types import SimpleNamespace
import threading

import numpy as np
import pytest

from voigt_radiance import gpu_runtime as runtime, raw


@pytest.fixture
def fake_opencl(monkeypatch):
    for name in runtime._ENVIRONMENT:
        monkeypatch.delenv(name, raising=False)
    runtime.clear_cache()
    state = SimpleNamespace(apis=[], buffers=[], copies=[], validate_calls=0,
                            copy_fails=False, build_fails=False, actual_options="-DGAAS_FADDEEVA_FAR_WING_SHORTCUT=0")
    devices = [SimpleNamespace(int_ptr=i + 1, name=f"GPU {i}", vendor="test", driver_version="1", type=1) for i in range(2)]
    class Platform:
        def __init__(self, device):
            self.device = device
        def get_devices(self, *, device_type):
            assert device_type == 1
            return [self.device]
    class Buffer:
        def __init__(self, ctx, flags, size):
            self.size, self.released = size, False
            state.buffers.append(self)
        def release(self):
            self.released = True
    def copy(queue, buffer, host, *, is_blocking):
        state.copies.append((buffer.size, host.dtype, is_blocking))
        if state.copy_fails:
            raise RuntimeError("probe copy failed")
    class API:
        def __init__(self, *, oclDevice):
            if state.build_fails:
                raise RuntimeError("program build failed")
            self.ctx = SimpleNamespace(devices=oclDevice)
            self.finishes = 0
            self.queue = SimpleNamespace(finish=self.finish)
            self.prg = SimpleNamespace(get_build_info=lambda *args: state.actual_options)
            state.apis.append(self)
        def finish(self):
            self.finishes += 1
        def get_active_device_info(self):
            return dict(type="GPU", name=self.ctx.devices[0].name, vendor="test", driver="1")
    def options(path):
        state.validate_calls += 1
        import os
        if os.getenv("PYOPENCL_BUILD_OPTIONS", "").strip():
            raise ValueError("external build options forbidden")
        return ["-I", path, "-DGAAS_FADDEEVA_FAR_WING_SHORTCUT=0"]
    cl = SimpleNamespace(get_platforms=lambda: [Platform(d) for d in devices], device_type=SimpleNamespace(GPU=1),
        mem_flags=SimpleNamespace(READ_WRITE=2), Buffer=Buffer, enqueue_copy=copy,
        program_build_info=SimpleNamespace(OPTIONS=1), __version__="mock")
    module = SimpleNamespace(cl=cl, Gaas_OCL_API=API, opencl_build_options=options,
        __file__=str(__file__))
    monkeypatch.setattr(runtime, "_load_api_module", lambda: module)
    state.devices = devices
    yield state
    runtime.clear_cache()


def test_reuse_per_backend_and_clear_cache(fake_opencl):
    state = fake_opencl
    with runtime.acquire_runtime("atomic") as first:
        original = first.api
        assert first.metadata["cache_hit"] is False and first.metadata["first_call"] is True
        assert first.metadata["t_startup_s"] > 0.
        assert first.metadata["startup_contract"] == runtime.STARTUP_CONTRACT
        assert first.metadata["startup_probe"]["bytes"] == 8
    with runtime.acquire_runtime("atomic") as repeat:
        assert repeat.api is original and repeat.metadata["cache_hit"] is True
        assert repeat.metadata["first_call"] is False and repeat.metadata["t_startup_s"] == 0.
    with runtime.acquire_runtime("block") as other_backend:
        assert other_backend.api is original and other_backend.metadata["first_call"] is True
        assert other_backend.metadata["created_for_backend"] == "atomic"
        assert other_backend.metadata["t_startup_s"] == 0.
    assert state.validate_calls == 3
    assert state.copies == [(8, np.dtype("float64"), True)]
    assert len(state.buffers) == 1 and state.buffers[0].released
    assert runtime.clear_cache() == 1
    with runtime.acquire_runtime("atomic") as after_clear:
        assert after_clear.api is not original and after_clear.metadata["first_call"]


def test_device_source_configuration_and_pid_are_isolated(fake_opencl, monkeypatch):
    seen = []
    with runtime.acquire_runtime("atomic", source_fingerprint=("first",)) as lease:
        seen.append(lease.api)
    monkeypatch.setenv("GAAS_OCL_DEVICE", "1")
    with runtime.acquire_runtime("atomic", source_fingerprint=("first",)) as lease:
        seen.append(lease.api)
        assert lease.api.ctx.devices[0] is fake_opencl.devices[1]
    with runtime.acquire_runtime("atomic", source_fingerprint=("changed",)) as lease:
        seen.append(lease.api)
    monkeypatch.setenv("GAAS_OCL_EXTRA_BUILD_OPTIONS", "-DGAAS_FADDEEVA_FAR_WING_SHORTCUT=0")
    with runtime.acquire_runtime("atomic", source_fingerprint=("changed",)) as lease:
        seen.append(lease.api)
    previous_pid = runtime._owner_pid
    monkeypatch.setattr(runtime, "_process_id", lambda: previous_pid + 1)
    with runtime.acquire_runtime("atomic", source_fingerprint=("changed",)) as lease:
        seen.append(lease.api)
        assert lease.metadata["process_id"] == previous_pid + 1
    assert len({id(api) for api in seen}) == 5


def test_cache_hit_revalidates_environment(fake_opencl, monkeypatch):
    with runtime.acquire_runtime("atomic"):
        pass
    monkeypatch.setenv("PYOPENCL_BUILD_OPTIONS", "-cl-denorms-are-zero")
    with pytest.raises(ValueError, match="external build options"):
        with runtime.acquire_runtime("atomic"):
            pytest.fail("unsafe environment reached execution")
    assert len(fake_opencl.apis) == 1


def test_module_loading_is_separately_timed_on_miss_and_hit(fake_opencl, monkeypatch):
    class Clock:
        value = 0.
        def perf_counter(self):
            return self.value
    clock = Clock()
    original_load = runtime._load_api_module
    calls = []
    def load():
        clock.value += 7. if not calls else 1.
        calls.append(True)
        return original_load()
    monkeypatch.setattr(runtime, "time", clock)
    monkeypatch.setattr(runtime, "_load_api_module", load)
    with runtime.acquire_runtime("atomic") as first:
        assert first.metadata["module_load_wall_s"] == 7.
        assert first.metadata["control_wall_s"] == 0.
        assert not first.metadata["cache_hit"] and first.metadata["startup_in_this_call"]
    with runtime.acquire_runtime("atomic") as repeat:
        assert repeat.metadata["module_load_wall_s"] == 1.
        assert repeat.metadata["control_wall_s"] == 0.
        assert repeat.metadata["cache_hit"] and repeat.metadata["t_startup_s"] == 0.
    assert clock.value == first.metadata["module_load_wall_s"] + repeat.metadata["module_load_wall_s"]


@pytest.mark.parametrize("option", ["-cl-denorms-are-zero", "-cl-fast-relaxed-math", "-cl-single-precision-constant"])
def test_unsafe_executed_build_is_never_cached(fake_opencl, option):
    fake_opencl.actual_options += " " + option
    with pytest.raises(RuntimeError, match="strict complete-Faddeeva"):
        with runtime.acquire_runtime("atomic"):
            pytest.fail("unsafe build reached execution")
    assert runtime.clear_cache() == 0
    assert fake_opencl.buffers[0].released


def test_probe_failure_releases_buffer_and_does_not_cache(fake_opencl):
    fake_opencl.copy_fails = True
    with pytest.raises(RuntimeError, match="probe copy failed"):
        with runtime.acquire_runtime("atomic"):
            pass
    assert fake_opencl.buffers[0].released and runtime.clear_cache() == 0
    fake_opencl.copy_fails = False
    with runtime.acquire_runtime("atomic") as lease:
        assert not lease.metadata["cache_hit"]
    assert len(fake_opencl.apis) == 2


def test_failed_scientific_call_invalidates_runtime(fake_opencl):
    with pytest.raises(RuntimeError, match="native call failed"):
        with runtime.acquire_runtime("block"):
            raise RuntimeError("native call failed")
    assert runtime.clear_cache() == 0
    with runtime.acquire_runtime("block") as next_call:
        assert next_call.metadata["first_call"] and not next_call.metadata["cache_hit"]


def test_clear_cache_waits_for_active_call(fake_opencl):
    entered, release, clearing, cleared = [threading.Event() for _ in range(4)]
    errors = []
    def active():
        try:
            with runtime.acquire_runtime("atomic"):
                entered.set()
                if not release.wait(5.):
                    raise RuntimeError("test release timeout")
        except BaseException as error:
            errors.append(error)
    def clear():
        clearing.set()
        runtime.clear_cache()
        cleared.set()
    worker = threading.Thread(target=active)
    worker.start()
    assert entered.wait(5.)
    cleaner = threading.Thread(target=clear)
    cleaner.start()
    assert clearing.wait(5.) and not cleared.wait(.05)
    release.set()
    worker.join(5.)
    cleaner.join(5.)
    assert not worker.is_alive() and not cleaner.is_alive() and not errors
    assert cleared.is_set()
    with runtime.acquire_runtime("atomic") as lease:
        assert not lease.metadata["cache_hit"]


def test_raw_timing_includes_full_work_but_excludes_audit_and_startup(monkeypatch):
    class Clock:
        value = 0.
        def perf_counter(self):
            return self.value
        def advance(self, seconds):
            self.value += seconds
    clock = Clock()
    monkeypatch.setattr(raw, "time", clock)
    source = raw.source_identity
    identity = raw.array_identity
    def source_audit():
        clock.advance(100.)
        return source()
    def array_audit(values):
        clock.advance(10.)
        return identity(values)
    monkeypatch.setattr(raw, "source_identity", source_audit)
    monkeypatch.setattr(raw, "array_identity", array_audit)
    def compute(packed, start, step, end, **kwargs):
        assert kwargs["use_metadata_cache"] is False and kwargs["use_grid_cache"] is False
        assert kwargs["profile_mode"] == "faddeeva" and kwargs["block_size"] == 256
        clock.advance(7.)  # packing is outside this mock but inside the same span
        return np.array([2300., 2300.5]), np.array([.2, .1]), {"kernel_s": .001}
    @contextmanager
    def acquire(*args, **kwargs):
        clock.advance(1200.)  # 200 module import/lookup, 1000 declared startup
        yield SimpleNamespace(api=SimpleNamespace(voigtSim_raw_blockdriven=compute,
            queue=SimpleNamespace(finish=lambda: clock.advance(3.))), device={"type": "GPU"},
            module=SimpleNamespace(cl=SimpleNamespace(__version__="mock"), __file__="mock"),
            build_options="-DGAAS_FADDEEVA_FAR_WING_SHORTCUT=0",
            metadata=dict(control_wall_s=0., module_load_wall_s=200., t_startup_s=1000., startup_in_this_call=True,
                startup_contract=runtime.STARTUP_CONTRACT, startup_complete=True, first_call=True, lock_wait_wall_s=0.))
    monkeypatch.setattr(runtime, "acquire_runtime", acquire)
    result = raw.compute_prepared([[1., 2300., .1, .1]], start=2300., end=2301., step=.5, backend="gpu-block")
    assert result.metadata["t_compute_s"] == 10.
    assert result.metadata["t_compute_s"] == sum(result.metadata["compute_phases_s"].values())
    assert result.metadata["audit_wall_s"] == 340.
    assert result.metadata["t_startup_s"] == 1000.
    assert result.metadata["compute_wall_s"] == 1350.
    assert result.metadata["compute_wall_s"] == sum(result.metadata[key] for key in ("t_compute_s", "t_startup_s", "audit_wall_s"))
    assert result.metadata["first_call"] and not result.metadata["benchmark_eligible"]
    assert result.metadata["actual_backend"] == "opencl_transient_block"


def test_supplied_cpu_pool_reports_startup_once():
    from voigt_radiance.parallel import PreparedCPUPool
    kwargs = dict(start=2300., end=2301., step=.1, backend="cpu", workers=1)
    with PreparedCPUPool(1) as pool:
        first = raw.compute_prepared([[1., 2300., .1, .1]], cpu_pool=pool, **kwargs)
        second = raw.compute_prepared([[1., 2300., .1, .1]], cpu_pool=pool, **kwargs)
    assert first.metadata["t_startup_s"] > 0. and not first.metadata["startup_in_this_call"]
    assert first.metadata["first_call"] and not first.metadata["benchmark_eligible"]
    assert second.metadata["t_startup_s"] == 0. and not second.metadata["first_call"]
    assert second.metadata["benchmark_eligible"] and second.metadata["teardown_wall_s"] == 0.
    np.testing.assert_array_equal(first.values, second.values)
