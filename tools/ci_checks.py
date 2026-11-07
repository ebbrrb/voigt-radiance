"""Installed-wheel CPU/PoCL checks; synthetic inputs only, no timing claims."""
from pathlib import Path
import argparse
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]

def wheel_path():
    paths = list((ROOT / 'dist').glob('voigt_radiance-*.whl'))
    if len(paths) != 1:
        raise RuntimeError('Expected exactly one built wheel')
    return paths[0]

def identity(wheel):
    import voigt_radiance
    installed = Path(voigt_radiance.__file__).resolve().parent
    if 'site-packages' not in installed.parts:
        raise RuntimeError('Must test an installed wheel, not the source tree')
    records = []
    with zipfile.ZipFile(wheel) as archive:
        for name in archive.namelist():
            if name.startswith('voigt_radiance/') and not name.endswith('/'):
                rel = name.split('/', 1)[1]
                data = (installed / rel).read_bytes()
                if data != archive.read(name):
                    raise RuntimeError('Installed resource mismatch: ' + rel)
                records.append({'relative': rel, 'sha256': hashlib.sha256(data).hexdigest()})
    return {'wheel_sha256': hashlib.sha256(wheel.read_bytes()).hexdigest(),
            'package_root': str(installed), 'resources': records, 'all_match': True}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['install', 'cpu', 'pocl'])
    args = parser.parse_args()
    wheel = wheel_path()
    if args.action == 'install':
        subprocess.run([sys.executable, '-m', 'pip', 'install', str(wheel) + '[test,physical]'], check=True)
        return
    out = ROOT / 'ci-results'
    out.mkdir(exist_ok=True)
    record = {'action': args.action, 'python': sys.version, 'before': identity(wheel),
              'performance_result': False}
    code = 0
    if args.action == 'cpu':
        import pytest
        code = pytest.main([str(ROOT / 'tests'), '-q', '--import-mode=importlib',
            '-p', 'no:cacheprovider', '--junitxml=' + str(out / 'cpu.xml')])
    else:
        import numpy as np
        import pyopencl as cl
        devices = [(i, d) for i, p in enumerate(cl.get_platforms())
                   for d in p.get_devices(device_type=cl.device_type.CPU)
                   if d.double_fp_config]
        if not devices:
            raise RuntimeError('No FP64-capable CPU OpenCL device; PoCL check is not a pass')
        platform_index, device = devices[0]
        os.environ['GAAS_OCL_DEVICE'] = str(platform_index)
        os.environ['GAAS_OCL_DEVICE_TYPE'] = 'CPU'
        from voigt_radiance import compute_prepared
        from voigt_radiance.raw import RAW_DTYPE, FIELDS
        from voigt_radiance._vendor.opencl.GAASOpenCL import Gaas_OCL_API
        count = 1200
        features = np.column_stack([np.linspace(1e-5, 2e-5, count),
            np.linspace(2100.1, 2100.9, count), np.full(count, .01), np.full(count, .1)])
        options = dict(start=2100., end=2101., step=.01, wing_mode='absolute', wing_abs_cm=25.)
        reference = compute_prepared(features, backend='cpu', **options)
        # This lane tests kernels on OpenCL CPU explicitly. The public GPU API
        # continues to reject CPU devices and is checked separately by the user.
        api = Gaas_OCL_API(oclDevice=[device])
        record['device'] = api.get_active_device_info()
        if record['device']['type'] != 'CPU':
            raise AssertionError('PoCL lane must use an actual CPU OpenCL device')
        record['scope'] = 'Native OpenCL kernels on CPU; not public GPU acceptance'
        packed = np.empty(count, dtype=RAW_DTYPE)
        for index, name in enumerate(FIELDS):
            packed[name] = features[:, index]
        record['checks'] = {}
        for mode in ('atomic', 'block'):
            method = api.voigtSim_raw if mode == 'atomic' else api.voigtSim_raw_blockdriven
            extra = {} if mode == 'atomic' else {'profile_mode': 'faddeeva', 'block_size': 256}
            grid, values = method(packed, options['start'], options['step'], options['end'],
                wing_mode=options['wing_mode'], wing_abs_cm=options['wing_abs_cm'], **extra)
            api.queue.finish()
            error = float(np.max(np.abs(values-reference.values))/np.max(np.abs(reference.values)))
            if not np.array_equal(grid, reference.grid) or not np.isfinite(error) or error > 1e-12:
                raise AssertionError((mode, error))
            record['checks'][mode] = {'peak_normalized_max_error': error, 'passed': True}
        record['build_options'] = api.prg.get_build_info(device, cl.program_build_info.OPTIONS)
        record['pyopencl'] = cl.__version__
    record['after'] = identity(wheel)
    record['exit_code'] = int(code)
    record['versions'] = {name: importlib.metadata.version(name) for name in ('voigt-radiance', 'numpy', 'scipy', 'pytest')}
    (out / (args.action + '.json')).write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
    raise SystemExit(code)

if __name__ == '__main__':
    main()
