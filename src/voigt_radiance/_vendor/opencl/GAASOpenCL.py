
#!/usr/bin/env python

import numpy as np
import pyopencl as cl
import os
import pathlib
import time
import hashlib

try:
    from .grid_utils import canonical_wavenumber_grid, line_window_indices
except ImportError:  # Module loaded from an unpackaged GAAS source directory.
    from grid_utils import canonical_wavenumber_grid, line_window_indices


WING_MODE_MAP = {
    "relative": 0,
    "gaas_like": 0,
    "absolute": 1,
    "hybrid": 2,
}

PROFILE_MODE_MAP = {
    "faddeeva": 0,
    "accurate": 0,
    "humlicek": 1,
    "fast": 1,
}


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return bool(default)
    return value.strip().lower() in {"1", "true", "yes", "on"}


def opencl_build_options(include_dir: str):
    # Fixed H-candidate precision; a sequence retains quoted include paths.
    if os.getenv("PYOPENCL_BUILD_OPTIONS", "").strip():
        raise ValueError("PYOPENCL_BUILD_OPTIONS is not supported by the qualified H candidate")
    if _env_flag("GAAS_OCL_FINITE_MATH_ONLY", default=False):
        raise ValueError("The H candidate requires finite-math-only OFF")
    extra = os.getenv("GAAS_OCL_EXTRA_BUILD_OPTIONS", "").strip()
    if extra not in {"", "-DGAAS_FADDEEVA_FAR_WING_SHORTCUT=0"}:
        raise ValueError("The H candidate requires fixed complete-Faddeeva build options")
    return ["-I", '"' + include_dir.replace("\\", "/") + '"', "-w",
            "-DGAAS_FADDEEVA_FAR_WING_SHORTCUT=0"]


class Gaas_OCL_API:
    def __init__(self, oclDevice = None) -> None:
        #init opencl program
        # os.environ["PYOPENCL_CTX"] = '0:1'
        # os.environ["GAAS_OCL_DEVICE"] = '1' #use this to change to a different opencl device - a different gpu if you have a multi gpu system
        # os.environ["GAAS_OCL_DEVICE_TYPE"] = 'GPU' or 'CPU' #use this to change to a cpu - defaults to GPU if nothing is specified
        pyopenCLDevice = 0
        pyopenCLDeviceType = 'GPU'
        if os.getenv("GAAS_OCL_DEVICE") is not None:
            pyopenCLDevice = int(os.getenv("GAAS_OCL_DEVICE"))

        if os.getenv('GAAS_OCL_DEVICE_TYPE') is not None:
            pyopenCLDeviceType = os.getenv('GAAS_OCL_DEVICE_TYPE')
            if(pyopenCLDeviceType == 'CPU'):
                pyopenCLDeviceType = 'CPU'
                print("Using CPU as openCL device")
            elif pyopenCLDeviceType != 'GPU':
                print("Invalid device type: ",pyopenCLDeviceType, " defaulting to GPU")
            
        if(oclDevice == None):
            platform = cl.get_platforms()
            # self.dev = platform[1].get_devices(device_type=cl.device_type.GPU) #use integrated GPU on 2 GPU computers
            if(pyopenCLDeviceType == 'CPU'):
                self.dev = platform[pyopenCLDevice].get_devices(device_type=cl.device_type.CPU)
            else:
                self.dev = platform[pyopenCLDevice].get_devices(device_type=cl.device_type.GPU)

            print("GAAS OpenCL: Using ",self.dev)
        else:
            self.dev = oclDevice

        self.ctx = cl.Context(devices=self.dev)
        self.queue = cl.CommandQueue(self.ctx)
        self.mf = cl.mem_flags
        thisFilePath = os.path.realpath(os.path.dirname(__file__))

        try:
            file = open(os.path.join(thisFilePath,"Gaas.c"))
            srcStr = file.read()
            file.close()
        except IOError:
            print("Failed to load opencl source files")
            exit(-1)

        self.prg = cl.Program(self.ctx, srcStr)
        # os.environ['GMX_GPU_DISABLE_COMPATIBILITY_CHECK'] = '1'
        hdrSearchPath = os.path.dirname(os.path.abspath(__file__)).replace("\\","/")

        self.prg.build(options=opencl_build_options(hdrSearchPath))
        print(self.prg.get_build_info(self.ctx.devices[0],cl.program_build_info.LOG))
        print(self.prg.get_info(cl.program_info.KERNEL_NAMES))
        self._knl_lineshapeVoigt = self.prg.lineshapeVoigt
        self._knl_lineshapeVoigt_raw = self.prg.lineshapeVoigt_raw
        self._knl_lineshapeVoigt_raw_blockdriven = self.prg.lineshapeVoigt_raw_blockdriven
        self._knl_lineshapeHTP = self.prg.lineshapeHTP
        self._raw_block_metadata_cache_key = None
        self._raw_block_metadata_cache = None
        self._raw_grid_cache_key = None
        self._raw_grid_cache = None

    @staticmethod
    def _device_type_to_str(dtype):
        if dtype & cl.device_type.GPU:
            return "GPU"
        if dtype & cl.device_type.CPU:
            return "CPU"
        if dtype & cl.device_type.ACCELERATOR:
            return "ACCELERATOR"
        return "UNKNOWN"

    def get_active_device_info(self):
        d = self.ctx.devices[0]
        return {
            "name": d.name.strip(),
            "vendor": d.vendor.strip(),
            "type": self._device_type_to_str(d.type),
            "platform": d.platform.name.strip(),
            "driver": d.driver_version.strip()
        }

    @staticmethod
    def _encode_wing_mode(wing_mode: str) -> int:
        key = str(wing_mode).strip().lower()
        if key not in WING_MODE_MAP:
            raise ValueError(f"Unsupported wing_mode: {wing_mode}")
        return WING_MODE_MAP[key]

    @staticmethod
    def _encode_profile_mode(profile_mode: str) -> int:
        key = str(profile_mode).strip().lower()
        if key not in PROFILE_MODE_MAP:
            raise ValueError(f"Unsupported profile_mode: {profile_mode}")
        return PROFILE_MODE_MAP[key]

    def runVoigtTest(self, wvn : np.array):
        wvn = wvn.astype(np.float64)
        wvn_g = cl.Buffer(self.ctx, self.mf.READ_ONLY | self.mf.COPY_HOST_PTR, hostbuf=wvn)
        out_g = cl.Buffer(self.ctx, self.mf.WRITE_ONLY, wvn.nbytes)
        knl = self.prg.voigtTest
        knl(self.queue,wvn.shape,None,out_g,wvn_g)
        out_np = np.empty_like(wvn)
        cl.enqueue_copy(self.queue, out_np, out_g)
        return out_np

    def getVoigtDBStructDatatype(self):
        """
            Returns the voigt feature database data structure which is compatible with the OpenCL code
        """
        return [('transWavenum','<f8'),('nAir','<f8'),('gammaAir','<f8'),('gammaSelf','<f8'),('refStrength','<f8'),('ePrimePrime','<f8'),('deltaAir','<f8')]
    
    def getVoigtRawStructDatatype(self):
        """
            Returns the voigt raw feature data structure which is compatible with the OpenCL code
            
            integratedArea;
            transWavenum;
            gammaD; //doppler (gaussian) broadening (HWHM)
            gamma0; //lorenzian broadening (HWHM)
        """
        return [('integratedArea','<f8'),('transWavenum','<f8'),('gammaD','<f8'),('gamma0','<f8')]
    
    def getHTPDBStructDatatype(self):
        """
            Returns the HTP feature database numpy data structure which is compatible with the OpenCL code
        """
        return [('transWavenum','<f8'),
                ('Gam0','<f8'),
                ('Gam2','<f8'),
                ('Delta0','<f8'),
                ('Delta2','<f8'),
                ('anuVC','<f8'),
                ('eta','<f8'),
                ('lineIntensity','<f8')]
    
    def voigtSim(self, 
                featureDatabase : np.array,
                temp : float,
                pressure : float,
                concentration : float,
                tipsRef : float,
                tipsTemp : float,
                wvnStart : float,
                wvnStep : float,
                wvnEnd : float,
                molarMass : float,
                isoAbundance : float,
                wing_mode : str = "relative",
                wing_halfwidth_mult : float = 50.0,
                wing_abs_cm : float = 50.0,
                wvnGrid = None,
                return_timing : bool = False
                ):
        t0 = time.perf_counter()
        wvn_np = canonical_wavenumber_grid(wvnStart, wvnEnd, wvnStep)
        wvn_g = cl.Buffer(self.ctx, self.mf.READ_ONLY | self.mf.COPY_HOST_PTR, wvn_np.nbytes, hostbuf = wvn_np) #wvns
        abs_g = cl.Buffer(self.ctx, self.mf.WRITE_ONLY, wvn_np.nbytes) #absorbance
        cl.enqueue_fill_buffer(self.queue,abs_g,np.float64(0),0,wvn_np.nbytes)
        db_g = cl.Buffer(self.ctx, self.mf.READ_ONLY | self.mf.COPY_HOST_PTR, featureDatabase.nbytes, hostbuf = featureDatabase) #feature DB
        prep_s = time.perf_counter() - t0

        knl = self._knl_lineshapeVoigt
        wing_mode_code = self._encode_wing_mode(wing_mode)
        
        linesperbatch = 6000
        offset = 0
        numFeats = featureDatabase.size
        t1 = time.perf_counter()
        while(offset<=np.size(featureDatabase)):
            nleft = numFeats-offset
            kernelSize = min(nleft,linesperbatch)
            if(kernelSize == 0):
                break
            knl(self.queue,(kernelSize,),None,
                wvn_g,
                db_g,
                abs_g,
                np.float64(temp),
                np.float64(pressure),
                np.float64(concentration),
                np.float64(tipsRef),
                np.float64(tipsTemp),
                np.float64(wvnStart),
                np.float64(wvnStep),
                np.int32(wvn_np.size),
                np.float64(molarMass),
                np.float64(isoAbundance),
                np.int32(wing_mode_code),
                np.float64(wing_halfwidth_mult),
                np.float64(wing_abs_cm),
                np.int32(offset))
             
            offset+=linesperbatch

        self.queue.finish()
        kernel_s = time.perf_counter() - t1

        t2 = time.perf_counter()
        abs_np = np.empty_like(wvn_np)
        copy_evt = cl.enqueue_copy(self.queue, abs_np, abs_g)
        copy_evt.wait()
        post_s = time.perf_counter() - t2
        if return_timing:
            timing = {
                "ocl_prep_s": prep_s,
                "kernel_s": kernel_s,
                "post_s": post_s,
                "ocl_total_s": prep_s + kernel_s + post_s
            }
            return (wvn_np,abs_np,timing)
        return (wvn_np,abs_np)
    
    def voigtSim_raw(self, 
                featureDatabase : np.array,
                wvnStart : float,
                wvnStep : float,
                wvnEnd : float,
                wing_mode : str = "relative",
                wing_halfwidth_mult : float = 50.0,
                wing_abs_cm : float = 50.0,
                return_timing : bool = False,
                ):
        
        magic_numbers = [2000,6000,8000,16000,32000,64000] #for some reason, running in batches of this many lines at a time is orders of magnitude faster 
        magic_num = 2000
        # for mn in magic_numbers:
            # if(np.size(featureDatabase)>magic_numbers)

        t0 = time.perf_counter()
        wvn_np = canonical_wavenumber_grid(wvnStart, wvnEnd, wvnStep)
        # Phase 2 candidate: reuse grid/output buffers when the simulation grid is unchanged.
        wvn_g = cl.Buffer(self.ctx, self.mf.READ_ONLY | self.mf.COPY_HOST_PTR, wvn_np.nbytes, hostbuf = wvn_np) #wvns
        abs_g = cl.Buffer(self.ctx, self.mf.READ_WRITE, wvn_np.nbytes) #absorbance
        cl.enqueue_fill_buffer(self.queue,abs_g,np.float64(0),0,wvn_np.nbytes)
        db_g = cl.Buffer(self.ctx, self.mf.READ_ONLY | self.mf.COPY_HOST_PTR, featureDatabase.nbytes, hostbuf = featureDatabase) #feature DB
        prep_s = time.perf_counter() - t0

        # Phase 2 candidate: select an alternate fast Voigt kernel here.
        knl = self._knl_lineshapeVoigt_raw
        wing_mode_code = self._encode_wing_mode(wing_mode)
        offset = 0
        numFeats = featureDatabase.size
        t1 = time.perf_counter()
        while(offset<=np.size(featureDatabase)):
            nleft = numFeats-offset

            #find magic number
            magic_num = magic_numbers[0]
            if(nleft > magic_numbers[-1]):
                magic_num = magic_numbers[-1]
            else:
                for i in range(len(magic_numbers)-1):
                    if(nleft >= magic_numbers[i] and nleft <= magic_numbers[i+1]):
                        magic_num = magic_numbers[i]

            kernelSize = min(nleft,magic_num)
            if(kernelSize == 0):
                break
            knl(self.queue,(kernelSize,1),None,
                wvn_g,
                db_g,
                abs_g,
                np.float64(wvnStart),
                np.float64(wvnStep),
                np.int32(wvn_np.size),
                np.int32(wing_mode_code),
                np.float64(wing_halfwidth_mult),
                np.float64(wing_abs_cm),
                np.int32(offset))
            offset += magic_num
            # print(offset)
        self.queue.finish()
        kernel_s = time.perf_counter() - t1
        t2 = time.perf_counter()
        abs_np = np.empty_like(wvn_np)
        copy_evt = cl.enqueue_copy(self.queue, abs_np, abs_g)
        copy_evt.wait()
        post_s = time.perf_counter() - t2
        if return_timing:
            timing = {
                "ocl_prep_s": prep_s,
                "kernel_s": kernel_s,
                "post_s": post_s,
                "ocl_total_s": prep_s + kernel_s + post_s
            }
            return (wvn_np,abs_np,timing)
        return (wvn_np,abs_np)

    @staticmethod
    def _array_identity_key(array):
        arr = np.asarray(array)
        dtype_key = tuple(arr.dtype.descr) if arr.dtype.names is not None else arr.dtype.str
        data_ptr = int(arr.__array_interface__["data"][0]) if arr.size else 0
        return (data_ptr, arr.shape, dtype_key, int(arr.nbytes))

    @staticmethod
    def _array_content_key(array):
        """Content-address an array used to construct reusable block metadata."""
        arr = np.ascontiguousarray(np.asarray(array))
        dtype_key = tuple(arr.dtype.descr) if arr.dtype.names is not None else arr.dtype.str
        digest = hashlib.sha256(memoryview(arr).cast("B")).hexdigest()
        return (arr.shape, dtype_key, int(arr.nbytes), digest)

    def _raw_block_metadata_key(self, featureDatabase, wvnStart, wvnStep, wvnCount,
                                wing_mode, wing_halfwidth_mult, wing_abs_cm, block_size,
                                line_halfwidth_cm=None, metadata_token=None):
        # Tokens are namespace hints, never substitutes for verifying mutable
        # feature/support content. A stale caller token must not upload cached
        # physical parameters. The O(N) digest still avoids sorting and candidate
        # reconstruction on a hit; fixed prepared sessions avoid this per-call
        # host preparation altogether.
        feature_key = ("content_sha256", self._array_content_key(featureDatabase))
        line_halfwidth_key = None
        if line_halfwidth_cm is not None:
            line_halfwidth_key = ("content_sha256", self._array_content_key(line_halfwidth_cm))
        metadata_key_mode = "content_sha256"
        token_key = None
        if metadata_token is not None:
            token_key = str(metadata_token)
            metadata_key_mode = "content_sha256_with_token"
        return (
            feature_key,
            float(wvnStart),
            float(wvnStep),
            int(wvnCount),
            self._encode_wing_mode(wing_mode),
            float(wing_halfwidth_mult),
            float(wing_abs_cm),
            int(block_size),
            line_halfwidth_key,
            token_key,
        ), metadata_key_mode

    def _raw_grid_buffers(self, wvn_np, wvnStart, wvnStep):
        key = (float(wvnStart), float(wvnStep), int(wvn_np.size), int(wvn_np.nbytes))
        if self._raw_grid_cache_key == key and self._raw_grid_cache is not None:
            return self._raw_grid_cache["wvn_g"], self._raw_grid_cache["abs_g"], True

        wvn_g = cl.Buffer(self.ctx, self.mf.READ_ONLY | self.mf.COPY_HOST_PTR, wvn_np.nbytes, hostbuf=wvn_np)
        abs_g = cl.Buffer(self.ctx, self.mf.WRITE_ONLY, wvn_np.nbytes)
        self._raw_grid_cache_key = key
        self._raw_grid_cache = {"wvn_g": wvn_g, "abs_g": abs_g}
        return wvn_g, abs_g, False

    def _raw_window_metadata(self, featureDatabase, wvnStart, wvnStep, wvnCount,
                             wing_mode, wing_halfwidth_mult, wing_abs_cm, block_size,
                             line_halfwidth_cm=None):
        t_sort0 = time.perf_counter()
        sort_idx = np.argsort(featureDatabase["transWavenum"])
        features_sorted = np.ascontiguousarray(featureDatabase[sort_idx])
        sort_s = time.perf_counter() - t_sort0

        t_window0 = time.perf_counter()
        centers = np.asarray(features_sorted["transWavenum"], dtype=np.float64)
        max_hw = np.maximum(
            np.asarray(features_sorted["gammaD"], dtype=np.float64),
            np.asarray(features_sorted["gamma0"], dtype=np.float64),
        )
        if line_halfwidth_cm is not None:
            supplied = np.asarray(line_halfwidth_cm, dtype=np.float64).reshape(-1)
            if supplied.size != int(featureDatabase.size):
                raise ValueError("line_halfwidth_cm must match the number of raw Voigt features.")
            if np.any(~np.isfinite(supplied)) or np.any(supplied < 0.0):
                raise ValueError("line_halfwidth_cm values must be finite and non-negative.")
            wing = np.asarray(supplied[sort_idx], dtype=np.float64)
            line_window_source = "per_line"
        else:
            wing_mode_code = self._encode_wing_mode(wing_mode)
            relative_wing = max_hw * float(wing_halfwidth_mult)
            if wing_mode_code == WING_MODE_MAP["absolute"]:
                wing = np.full_like(relative_wing, float(wing_abs_cm), dtype=np.float64)
            elif wing_mode_code == WING_MODE_MAP["hybrid"]:
                wing = np.maximum(relative_wing, float(wing_abs_cm))
            else:
                wing = relative_wing
            line_window_source = "global"

        line_lo, line_hi, valid = line_window_indices(
            centers,
            wing,
            wvnStart,
            wvnStep,
            wvnCount,
        )
        if not np.all(valid):
            features_sorted = np.ascontiguousarray(features_sorted[valid])
            line_lo = line_lo[valid]
            line_hi = line_hi[valid]
            wing = wing[valid]

        line_window_lo = np.ascontiguousarray(line_lo.astype(np.int32))
        line_window_hi = np.ascontiguousarray(line_hi.astype(np.int32))
        n_blocks = int((int(wvnCount) + int(block_size) - 1) // int(block_size))
        block_lo = np.ascontiguousarray((line_window_lo // int(block_size)).astype(np.int32))
        block_hi = np.ascontiguousarray((line_window_hi // int(block_size)).astype(np.int32))
        line_points = (line_hi - line_lo + 1).astype(np.int64)
        total_contributions = int(np.sum(line_points, dtype=np.int64)) if line_points.size else 0
        window_s = time.perf_counter() - t_window0
        return {
            "features_sorted": features_sorted,
            "line_window_lo": line_window_lo,
            "line_window_hi": line_window_hi,
            "block_lo": block_lo,
            "block_hi": block_hi,
            "n_blocks": n_blocks,
            "n_valid_lines": int(features_sorted.size),
            "total_contributions": total_contributions,
            "max_line_points": int(np.max(line_points)) if line_points.size else 0,
            "mean_line_points": float(np.mean(line_points)) if line_points.size else 0.0,
            "line_window_source": line_window_source,
            "line_halfwidth_min_cm": float(np.min(wing)) if wing.size else 0.0,
            "line_halfwidth_max_cm": float(np.max(wing)) if wing.size else 0.0,
            "line_halfwidth_mean_cm": float(np.mean(wing)) if wing.size else 0.0,
            "sort_s": sort_s,
            "window_s": window_s,
        }

    @staticmethod
    def _raw_block_candidates(block_lo, block_hi, n_blocks, chunk_lines=1000000):
        spans = (block_hi.astype(np.int64) - block_lo.astype(np.int64) + 1)
        total_candidates = int(np.sum(spans, dtype=np.int64)) if spans.size else 0
        if total_candidates > np.iinfo(np.int32).max:
            raise MemoryError("Block candidate list exceeds int32 OpenCL indexing capacity.")

        block_offsets = np.zeros(int(n_blocks) + 1, dtype=np.int64)
        if total_candidates == 0:
            return np.zeros(1, dtype=np.int32), block_offsets.astype(np.int32), 0, 0, 0.0

        block_ids = np.empty(total_candidates, dtype=np.int32)
        line_ids = np.empty(total_candidates, dtype=np.int32)
        cursor = 0
        n_lines = int(spans.size)
        for chunk_start in range(0, n_lines, int(chunk_lines)):
            chunk_end = min(chunk_start + int(chunk_lines), n_lines)
            spans_c = spans[chunk_start:chunk_end]
            total_c = int(np.sum(spans_c, dtype=np.int64))
            if total_c == 0:
                continue
            local_starts = np.cumsum(spans_c, dtype=np.int64) - spans_c
            repeated_starts = np.repeat(block_lo[chunk_start:chunk_end].astype(np.int32), spans_c)
            repeated_offsets = np.arange(total_c, dtype=np.int64) - np.repeat(local_starts, spans_c)
            block_ids[cursor:cursor + total_c] = repeated_starts + repeated_offsets.astype(np.int32)
            line_ids[cursor:cursor + total_c] = np.repeat(
                np.arange(chunk_start, chunk_end, dtype=np.int32),
                spans_c,
            )
            cursor += total_c

        block_counts = np.bincount(block_ids, minlength=int(n_blocks)).astype(np.int64)
        block_offsets[1:] = np.cumsum(block_counts, dtype=np.int64)
        if block_offsets[-1] > np.iinfo(np.int32).max:
            raise MemoryError("Block offsets exceed int32 OpenCL indexing capacity.")

        order = np.argsort(block_ids, kind="stable")
        block_line_indices = np.ascontiguousarray(line_ids[order], dtype=np.int32)
        max_block_candidates = int(np.max(block_counts)) if block_counts.size else 0
        mean_block_candidates = float(np.mean(block_counts)) if block_counts.size else 0.0
        return block_line_indices, np.ascontiguousarray(block_offsets.astype(np.int32)), total_candidates, max_block_candidates, mean_block_candidates

    def voigtSim_raw_blockdriven(self,
                featureDatabase : np.array,
                wvnStart : float,
                wvnStep : float,
                wvnEnd : float,
                wing_mode : str = "relative",
                wing_halfwidth_mult : float = 50.0,
                wing_abs_cm : float = 50.0,
                line_halfwidth_cm = None,
                block_size : int = 256,
                profile_mode : str = "faddeeva",
                use_metadata_cache : bool = True,
                use_grid_cache : bool = True,
                metadata_token = None,
                return_timing : bool = False,
                ):
        block_size = int(block_size)
        if block_size <= 0 or block_size > 256:
            raise ValueError("block_size must be in the range 1..256.")
        profile_mode_code = self._encode_profile_mode(profile_mode)

        t_meta0 = time.perf_counter()
        wvn_np = canonical_wavenumber_grid(wvnStart, wvnEnd, wvnStep)
        metadata_key, metadata_key_mode = self._raw_block_metadata_key(
            featureDatabase,
            wvnStart,
            wvnStep,
            wvn_np.size,
            wing_mode,
            wing_halfwidth_mult,
            wing_abs_cm,
            block_size,
            line_halfwidth_cm,
            metadata_token,
        )
        metadata_cache_hit = bool(
            use_metadata_cache
            and self._raw_block_metadata_cache_key == metadata_key
            and self._raw_block_metadata_cache is not None
        )
        if metadata_cache_hit:
            cached = self._raw_block_metadata_cache
            meta = cached["meta"]
            block_line_indices = cached["block_line_indices"]
            block_offsets = cached["block_offsets"]
            total_candidates = cached["total_candidates"]
            max_block_candidates = cached["max_block_candidates"]
            mean_block_candidates = cached["mean_block_candidates"]
            sort_s = 0.0
            window_s = 0.0
            candidate_s = 0.0
        else:
            meta = self._raw_window_metadata(
                featureDatabase,
                wvnStart,
                wvnStep,
                wvn_np.size,
                wing_mode,
                wing_halfwidth_mult,
                wing_abs_cm,
                block_size,
                line_halfwidth_cm,
            )
            t_candidate0 = time.perf_counter()
            block_line_indices, block_offsets, total_candidates, max_block_candidates, mean_block_candidates = self._raw_block_candidates(
                meta["block_lo"],
                meta["block_hi"],
                meta["n_blocks"],
            )
            candidate_s = time.perf_counter() - t_candidate0
            sort_s = meta["sort_s"]
            window_s = meta["window_s"]
            if use_metadata_cache:
                self._raw_block_metadata_cache_key = metadata_key
                self._raw_block_metadata_cache = {
                    "meta": meta,
                    "block_line_indices": block_line_indices,
                    "block_offsets": block_offsets,
                    "total_candidates": total_candidates,
                    "max_block_candidates": max_block_candidates,
                    "mean_block_candidates": mean_block_candidates,
                }
        metadata_s = time.perf_counter() - t_meta0

        t0 = time.perf_counter()
        if use_grid_cache:
            wvn_g, abs_g, grid_cache_hit = self._raw_grid_buffers(wvn_np, wvnStart, wvnStep)
        else:
            wvn_g = cl.Buffer(self.ctx, self.mf.READ_ONLY | self.mf.COPY_HOST_PTR, wvn_np.nbytes, hostbuf = wvn_np)
            abs_g = cl.Buffer(self.ctx, self.mf.WRITE_ONLY, wvn_np.nbytes)
            grid_cache_hit = False
        db_g = cl.Buffer(self.ctx, self.mf.READ_ONLY | self.mf.COPY_HOST_PTR, meta["features_sorted"].nbytes, hostbuf = meta["features_sorted"])
        lo_g = cl.Buffer(self.ctx, self.mf.READ_ONLY | self.mf.COPY_HOST_PTR, meta["line_window_lo"].nbytes, hostbuf = meta["line_window_lo"])
        hi_g = cl.Buffer(self.ctx, self.mf.READ_ONLY | self.mf.COPY_HOST_PTR, meta["line_window_hi"].nbytes, hostbuf = meta["line_window_hi"])
        offsets_g = cl.Buffer(self.ctx, self.mf.READ_ONLY | self.mf.COPY_HOST_PTR, block_offsets.nbytes, hostbuf = block_offsets)
        candidates_g = cl.Buffer(self.ctx, self.mf.READ_ONLY | self.mf.COPY_HOST_PTR, block_line_indices.nbytes, hostbuf = block_line_indices)
        prep_s = time.perf_counter() - t0

        knl = self._knl_lineshapeVoigt_raw_blockdriven
        global_size = (meta["n_blocks"] * block_size,)
        local_size = (block_size,)
        t1 = time.perf_counter()
        knl(self.queue,global_size,local_size,
            wvn_g,
            db_g,
            lo_g,
            hi_g,
            offsets_g,
            candidates_g,
            abs_g,
            np.int32(wvn_np.size),
            np.int32(block_size),
            np.int32(profile_mode_code))
        self.queue.finish()
        kernel_s = time.perf_counter() - t1

        t2 = time.perf_counter()
        abs_np = np.empty_like(wvn_np)
        copy_evt = cl.enqueue_copy(self.queue, abs_np, abs_g)
        copy_evt.wait()
        post_s = time.perf_counter() - t2
        if return_timing:
            candidate_counts = np.diff(
                np.asarray(block_offsets, dtype=np.int64)
            )
            if candidate_counts.size:
                candidate_count_p95 = float(
                    np.percentile(candidate_counts, 95.0)
                )
                empty_block_fraction = float(
                    np.mean(candidate_counts == 0)
                )
                near_empty_block_fraction = float(
                    np.mean(candidate_counts <= 4)
                )
            else:
                candidate_count_p95 = 0.0
                empty_block_fraction = 0.0
                near_empty_block_fraction = 0.0
            timing = {
                "metadata_s": metadata_s,
                "sort_s": sort_s,
                "window_s": window_s,
                "candidate_s": candidate_s,
                "metadata_key_mode": metadata_key_mode,
                "ocl_prep_s": prep_s,
                "kernel_s": kernel_s,
                "post_s": post_s,
                "ocl_total_s": metadata_s + prep_s + kernel_s + post_s,
                "raw_kernel_mode": "block",
                "raw_block_size": block_size,
                "raw_profile_mode": "humlicek" if profile_mode_code == 1 else "faddeeva",
                "metadata_cache_hit": metadata_cache_hit,
                "grid_cache_hit": grid_cache_hit,
                "n_blocks": meta["n_blocks"],
                "n_valid_lines": meta["n_valid_lines"],
                "total_contributions": meta["total_contributions"],
                "total_block_candidates": int(total_candidates),
                "max_line_points": meta["max_line_points"],
                "mean_line_points": meta["mean_line_points"],
                "line_window_source": meta["line_window_source"],
                "line_halfwidth_min_cm": meta["line_halfwidth_min_cm"],
                "line_halfwidth_max_cm": meta["line_halfwidth_max_cm"],
                "line_halfwidth_mean_cm": meta["line_halfwidth_mean_cm"],
                "max_block_candidates": max_block_candidates,
                "mean_block_candidates": mean_block_candidates,
                "candidate_count_p95": candidate_count_p95,
                "empty_block_fraction": empty_block_fraction,
                "near_empty_block_fraction": near_empty_block_fraction,
                "block_check_overhead": float(total_candidates * block_size / meta["total_contributions"]) if meta["total_contributions"] else 0.0,
            }
            return (wvn_np,abs_np,timing)
        return (wvn_np,abs_np)
    
    def HTPSim( self, 
                featureDatabase : np.array,
                temp : float,
                wvnStart : float,
                wvnStep : float,
                wvnEnd : float,
                molarMass : float,
                wing_mode : str = "relative",
                wing_halfwidth_mult : float = 50.0,
                wing_abs_cm : float = 50.0,
                ):
        
        magic_numbers = [2000,6000,8000,16000,32000,64000] #for some reason, running in batches of this many lines at a time is orders of magnitude faster 
        magic_num = 2000

        wvn_np = canonical_wavenumber_grid(wvnStart, wvnEnd, wvnStep)

        wvn_g = cl.Buffer(self.ctx, self.mf.READ_ONLY | self.mf.COPY_HOST_PTR, wvn_np.nbytes, hostbuf = wvn_np) #wvns
        abs_g = cl.Buffer(self.ctx, self.mf.WRITE_ONLY, wvn_np.nbytes) #absorbance

        cl.enqueue_fill_buffer(self.queue,abs_g,np.float64(0),0,wvn_np.nbytes)
        db_g = cl.Buffer(self.ctx, self.mf.READ_ONLY | self.mf.COPY_HOST_PTR, featureDatabase.nbytes, hostbuf = featureDatabase) #feature DB

        knl = self._knl_lineshapeHTP
        wing_mode_code = self._encode_wing_mode(wing_mode)

        offset = 0
        numFeats = featureDatabase.size
        while(offset<=np.size(featureDatabase)):
            nleft = numFeats-offset
            #find magic number
            magic_num = magic_numbers[0]
            if(nleft > magic_numbers[-1]):
                magic_num = magic_numbers[-1]
            else:
                for i in range(len(magic_numbers)-1):
                    if(nleft >= magic_numbers[i] and nleft <= magic_numbers[i+1]):
                        magic_num = magic_numbers[i]

            kernelSize = min(nleft,magic_num)
            if(kernelSize == 0):
                break
            knl(self.queue,(kernelSize,1),None,
                wvn_g,
                db_g,
                abs_g,
                np.float64(temp),
                np.float64(wvnStart),
                np.float64(wvnStep),
                np.int32(wvn_np.size),
                np.float64(molarMass),
                np.int32(wing_mode_code),
                np.float64(wing_halfwidth_mult),
                np.float64(wing_abs_cm),
                np.int32(offset))
            offset+=magic_num
        self.queue.finish()
        abs_np = np.empty_like(wvn_np)
        copy_evt = cl.enqueue_copy(self.queue, abs_np, abs_g)
        copy_evt.wait()
        return (wvn_np,abs_np)

    #maps molecule id to molar mass and isotope abundance
    molMassMap = {"H2O1" : 18.010565 ,  "H2O2" : 20.014811 ,  "H2O3" : 19.01478 ,  "H2O4" : 19.01674 ,  "H2O5" : 21.020985 ,  "H2O6" : 20.020956 ,  "H2O7" : 20.022915 ,  "CO21" : 43.98983 ,  "CO22" : 44.993185 ,  "CO23" : 45.994076 ,  "CO24" : 44.994045 ,  "CO25" : 46.997431 ,  "CO26" : 45.9974 ,  "CO27" : 47.99832 ,  "CO28" : 46.998291 ,  "CO29" : 45.998262 ,  "CO210" : 49.001675 ,  "CO211" : 48.001646 ,  "CO212" : 47.001618 ,  "O31" : 47.984745 ,  "O32" : 49.988991 ,  "O33" : 49.988991 ,  "O34" : 48.98896 ,  "O35" : 48.98896 ,  "N2O1" : 44.001062 ,  "N2O2" : 44.998096 ,  "N2O3" : 44.998096 ,  "N2O4" : 46.005308 ,  "N2O5" : 45.005278 ,  "CO1" : 27.994915 ,  "CO2" : 28.99827 ,  "CO3" : 29.999161 ,  "CO4" : 28.99913 ,  "CO5" : 31.002516 ,  "CO6" : 30.002485 ,  "CH41" : 16.0313 ,  "CH42" : 17.034655 ,  "CH43" : 17.037475 ,  "CH44" : 18.04083 ,  "O21" : 31.98983 ,  "O22" : 33.994076 ,  "O23" : 32.994045 ,  "NO1" : 29.997989 ,  "NO2" : 30.995023 ,  "NO3" : 32.002234 ,  "SO21" : 63.961901 ,  "SO22" : 65.957695 ,  "SO23" : 64.961286 ,  "SO24" : 65.966146 ,  "NO21" : 45.992904 ,  "NO22" : 46.989938 ,  "NH31" : 17.026549 ,  "NH32" : 18.023583 ,  "HNO31" : 62.995644 ,  "HNO32" : 63.992678 ,  "OH1" : 17.00274 ,  "OH2" : 19.006986 ,  "OH3" : 18.008915 ,  "HF1" : 20.006229 ,  "HF2" : 21.012404 ,  "HCl1" : 35.976678 ,  "HCl2" : 37.973729 ,  "HCl3" : 36.982853 ,  "HCl4" : 38.979904 ,  "HBr1" : 79.92616 ,  "HBr2" : 81.924115 ,  "HBr3" : 80.932336 ,  "HBr4" : 82.930289 ,  "HI1" : 127.912297 ,  "HI2" : 128.918472 ,  "ClO1" : 50.963768 ,  "ClO2" : 52.960819 ,  "OCS1" : 59.966986 ,  "OCS2" : 61.96278 ,  "OCS3" : 60.970341 ,  "OCS4" : 60.966371 ,  "OCS5" : 61.971231 ,  "OCS6" : 62.966137 ,  "H2CO1" : 30.010565 ,  "H2CO2" : 31.01392 ,  "H2CO3" : 32.014811 ,  "HOCl1" : 51.971593 ,  "HOCl2" : 53.968644 ,  "N21" : 28.006148 ,  "N22" : 29.003182 ,  "HCN1" : 27.010899 ,  "HCN2" : 28.014254 ,  "HCN3" : 28.007933 ,  "CH3Cl1" : 49.992328 ,  "CH3Cl2" : 51.989379 ,  "H2O21" : 34.00548 ,  "C2H21" : 26.01565 ,  "C2H22" : 27.019005 ,  "C2H23" : 27.021825 ,  "C2H61" : 30.04695 ,  "C2H62" : 31.050305 ,  "PH31" : 33.997241 ,  "COF21" : 65.991722 ,  "COF22" : 66.995078 ,  "SF61" : 145.962494 ,  "H2S1" : 33.987721 ,  "H2S2" : 35.983515 ,  "H2S3" : 34.987105 ,  "HCOOH1" : 46.00548 ,  "HO21" : 32.997655 ,  "O1" : 15.994915 ,  "ClONO21" : 96.956672 ,  "ClONO22" : 98.953723 ,  "NO+1" : 29.997989 ,  "HOBr1" : 95.921076 ,  "HOBr2" : 97.91903 ,  "C2H41" : 28.0313 ,  "C2H42" : 29.034655 ,  "CH3OH1" : 32.026215 ,  "CH3Br1" : 93.941811 ,  "CH3Br2" : 95.939764 ,  "CH3CN1" : 41.026549 ,  "CF41" : 87.993616 ,  "C4H21" : 50.01565 ,  "HC3N1" : 51.010899 ,  "H21" : 2.01565 ,  "H22" : 3.021825 ,  "CS1" : 43.97207 ,  "CS2" : 45.967866 ,  "CS3" : 44.975425 ,  "CS4" : 44.971456 ,  "SO31" : 79.956815 ,  "C2N21" : 52.006148 ,  "COCl21" : 97.93262 ,  "COCl22" : 99.929672 ,  "SO1" : 47.966986 ,  "SO2" : 49.962782 ,  "SO3" : 49.971231 ,  "CH3F1" : 34.021878 ,  "GeH41" : 77.952479 ,  "GeH42" : 75.95338 ,  "GeH43" : 73.95555 ,  "GeH44" : 76.954764 ,  "GeH45" : 79.952703 ,  "CS21" : 75.94414 ,  "CS22" : 77.939936 ,  "CS23" : 76.943526 ,  "CS24" : 76.947495 ,  "CH3I1" : 141.927947 ,  "NF31" : 70.998286}
    isoAbundanceMap = {"H2O1" : 0.997317 ,  "H2O2" : 0.00199983 ,  "H2O3" : 0.000371884 ,  "H2O4" : 0.000310693 ,  "H2O5" : 6.23003e-07 ,  "H2O6" : 1.15853e-07 ,  "H2O7" : 2.41974e-08 ,  "CO21" : 0.984204 ,  "CO22" : 0.0110574 ,  "CO23" : 0.00394707 ,  "CO24" : 0.000733989 ,  "CO25" : 4.43446e-05 ,  "CO26" : 8.24623e-06 ,  "CO27" : 3.95734e-06 ,  "CO28" : 1.4718e-06 ,  "CO29" : 1.36847e-07 ,  "CO210" : 4.446e-08 ,  "CO211" : 1.65354e-08 ,  "CO212" : 1.53745e-09 ,  "O31" : 0.992901 ,  "O32" : 0.00398194 ,  "O33" : 0.00199097 ,  "O34" : 0.000740475 ,  "O35" : 0.000370237 ,  "N2O1" : 0.990333 ,  "N2O2" : 0.00364093 ,  "N2O3" : 0.00364093 ,  "N2O4" : 0.00198582 ,  "N2O5" : 0.00036928 ,  "CO1" : 0.986544 ,  "CO2" : 0.0110836 ,  "CO3" : 0.00197822 ,  "CO4" : 0.000367867 ,  "CO5" : 2.2225e-05 ,  "CO6" : 4.13292e-06 ,  "CH41" : 0.988274 ,  "CH42" : 0.0111031 ,  "CH43" : 0.000615751 ,  "CH44" : 6.91785e-06 ,  "O21" : 0.995262 ,  "O22" : 0.00399141 ,  "O23" : 0.000742235 ,  "NO1" : 0.993974 ,  "NO2" : 0.00365431 ,  "NO3" : 0.00199312 ,  "SO21" : 0.945678 ,  "SO22" : 0.0419503 ,  "SO23" : 0.00746446 ,  "SO24" : 0.00379256 ,  "NO21" : 0.991616 ,  "NO22" : 0.00364564 ,  "NH31" : 0.995872 ,  "NH32" : 0.00366129 ,  "HNO31" : 0.98911 ,  "HNO32" : 0.00363643 ,  "OH1" : 0.997473 ,  "OH2" : 0.00200014 ,  "OH3" : 0.000155371 ,  "HF1" : 0.999844 ,  "HF2" : 0.000155741 ,  "HCl1" : 0.757587 ,  "HCl2" : 0.242257 ,  "HCl3" : 0.000118005 ,  "HCl4" : 3.7735e-05 ,  "HBr1" : 0.506781 ,  "HBr2" : 0.493063 ,  "HBr3" : 7.89384e-05 ,  "HBr4" : 7.68016e-05 ,  "HI1" : 0.999844 ,  "HI2" : 0.000155741 ,  "ClO1" : 0.755908 ,  "ClO2" : 0.24172 ,  "OCS1" : 0.937395 ,  "OCS2" : 0.0415828 ,  "OCS3" : 0.0105315 ,  "OCS4" : 0.00739908 ,  "OCS5" : 0.00187967 ,  "OCS6" : 0.000467176 ,  "H2CO1" : 0.986237 ,  "H2CO2" : 0.0110802 ,  "H2CO3" : 0.00197761 ,  "HOCl1" : 0.75579 ,  "HOCl2" : 0.241683 ,  "N21" : 0.992687 ,  "N22" : 0.00729916 ,  "HCN1" : 0.985114 ,  "HCN2" : 0.0110676 ,  "HCN3" : 0.00362174 ,  "CH3Cl1" : 0.748937 ,  "CH3Cl2" : 0.239491 ,  "H2O21" : 0.994952 ,  "C2H21" : 0.977599 ,  "C2H22" : 0.0219663 ,  "C2H23" : 0.00030455 ,  "C2H61" : 0.97699 ,  "C2H62" : 0.0219526 ,  "PH31" : 0.999533 ,  "COF21" : 0.986544 ,  "COF22" : 0.0110837 ,  "SF61" : 0.95018 ,  "H2S1" : 0.949884 ,  "H2S2" : 0.0421369 ,  "H2S3" : 0.00749766 ,  "HCOOH1" : 0.983898 ,  "HO21" : 0.995107 ,  "O1" : 0.997628 ,  "ClONO21" : 0.74957 ,  "ClONO22" : 0.239694 ,  "NO+1" : 0.993974 ,  "HOBr1" : 0.505579 ,  "HOBr2" : 0.491894 ,  "C2H41" : 0.977294 ,  "C2H42" : 0.0219595 ,  "CH3OH1" : 0.98593 ,  "CH3Br1" : 0.500995 ,  "CH3Br2" : 0.487433 ,  "CH3CN1" : 0.973866 ,  "CF41" : 0.98889 ,  "C4H21" : 0.955998 ,  "HC3N1" : 0.963346 ,  "H21" : 0.999688 ,  "H22" : 0.000311432 ,  "CS1" : 0.939624 ,  "CS2" : 0.0416817 ,  "CS3" : 0.0105565 ,  "CS4" : 0.00741668 ,  "SO31" : 0.943434 ,  "C2N21" : 0.970752 ,  "COCl21" : 0.566392 ,  "COCl22" : 0.362235 ,  "SO1" : 0.947926 ,  "SO2" : 0.04205 ,  "SO3" : 0.00190079 ,  "CH3F1" : 0.988428 ,  "GeH41" : 0.365172 ,  "GeH42" : 0.274129 ,  "GeH43" : 0.205072 ,  "GeH44" : 0.0775517 ,  "GeH45" : 0.0775517 ,  "CS21" : 0.892811 ,  "CS22" : 0.0792103 ,  "CS23" : 0.0140944 ,  "CS24" : 0.0100306 ,  "CH3I1" : 0.988428 ,  "NF31" : 0.996337}
