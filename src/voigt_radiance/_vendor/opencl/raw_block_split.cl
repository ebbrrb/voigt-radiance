/*
 * Compact partial storage for the existing experimental dense-split kernel.
 * Adapted from tools/current_revision/kernels/dense_split.cl; candidate tasks
 * and arithmetic order are retained, while unsplit tasks have no partial slot.
 * Adapted from lineshapeVoigt_raw_blockdriven in Gaas.c; the original local
 * feature reuse, literal support test and complete profile evaluation remain.
 * Append this source after Gaas.c; it uses that file's featureDataVoigtRaw,
 * voigtSingleProfile and RAW_BLOCK_CHUNK definitions. The Faddeeva implementation
 * remains in Gaas.c under its Massachusetts Institute of Technology notice.
 *
 * Copyright (c) 2021 Charlie Callahan
 *
 * Permission is hereby granted, free of charge, to any person obtaining
 * a copy of this software and associated documentation files (the
 * "Software"), to deal in the Software without restriction, including
 * without limitation the rights to use, copy, modify, merge, publish,
 * distribute, sublicense, and/or sell copies of the Software, and to
 * permit persons to whom the Software is furnished to do so, subject to
 * the following conditions:
 *
 * The above copyright notice and this permission notice shall be
 * included in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
 * NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE
 * LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
 * OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION
 * WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 */

/* Host contract:
 * - Launch one-dimensional workgroups with local_size == blockSize > 0.
 * - Every spectral block has at least one task, including empty candidates.
 * - Tasks for block b occupy [blockTaskOffsets[b], blockTaskOffsets[b+1]);
 *   each taskBlocks[t] equals b, and its [taskStarts[t], taskEnds[t]) range
 *   partitions that block's original candidate interval, in original order.
 * - All candidate, task and block metadata use valid nonnegative int indices.
 * - blockPartialOffsets is the prefix sum of task counts for split blocks,
 *   with zero increment for unsplit blocks. partial stores only these slots,
 *   each containing blockSize doubles; indices use size_t.
 * - The reduce launch waits for this kernel to complete. splitBlockIds contains
 *   each block with more than one task exactly once, and no other blocks.
 *
 * Splitting changes floating-point grouping, though each task and the final
 * reduction have a fixed order. It therefore requires numerical qualification
 * against the unsplit spectrum; it does not promise bitwise equality.
 */
__kernel void raw_dense_split_compact_partial(
    __global const double *wavenums,
    __global const struct featureDataVoigtRaw *features,
    __global const int *lineWindowLo,
    __global const int *lineWindowHi,
    __global const int *blockLineIndices,
    __global const int *taskBlocks,
    __global const int *taskStarts,
    __global const int *taskEnds,
    __global const int *blockTaskOffsets,
    __global const int *blockPartialOffsets,
    __global double *partial,
    __global double *output,
    int wavenumCount,
    int blockSize,
    int profileMode)
{
    const int lid = (int)get_local_id(0);
    const size_t taskId = get_group_id(0);
    const int blockId = taskBlocks[taskId];
    const size_t gridIndex = (size_t)blockId * (size_t)blockSize + (size_t)lid;
    const int active = gridIndex < (size_t)wavenumCount;
    /* Only active lanes use gridInd; size_t arithmetic avoids overflow at the
     * final incomplete block even when wavenumCount approaches INT_MAX. */
    const int gridInd = active ? (int)gridIndex : 0;
    const double wavenum = active ? wavenums[gridIndex] : 0.0;
    double accum = 0.0;

    __local int localLo[RAW_BLOCK_CHUNK];
    __local int localHi[RAW_BLOCK_CHUNK];
    __local double localArea[RAW_BLOCK_CHUNK];
    __local double localCenter[RAW_BLOCK_CHUNK];
    __local double localGammaD[RAW_BLOCK_CHUNK];
    __local double localGamma0[RAW_BLOCK_CHUNK];

    const int candidateEnd = taskEnds[taskId];
    int chunkStart = taskStarts[taskId];
    while (chunkStart < candidateEnd)
    {
        const int chunkCount = min(candidateEnd - chunkStart, RAW_BLOCK_CHUNK);
        for (int loadInd = lid; loadInd < chunkCount; loadInd += blockSize)
        {
            const int lineInd = blockLineIndices[chunkStart + loadInd];
            localLo[loadInd] = lineWindowLo[lineInd];
            localHi[loadInd] = lineWindowHi[lineInd];
            localArea[loadInd] = features[lineInd].integratedArea;
            localCenter[loadInd] = features[lineInd].transWavenum;
            localGammaD[loadInd] = features[lineInd].gammaD;
            localGamma0[loadInd] = features[lineInd].gamma0;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (active)
        {
            for (int k = 0; k < chunkCount; ++k)
            {
                if (localLo[k] <= gridInd && gridInd <= localHi[k])
                {
                    accum += localArea[k] * voigtSingleProfile(
                        wavenum - localCenter[k], localGammaD[k], localGamma0[k], profileMode);
                }
            }
        }
        /* All lanes, including those beyond the output tail, reach both
         * barriers. No lane overwrites local parameters while another reads. */
        barrier(CLK_LOCAL_MEM_FENCE);
        /* Advancing by the actual count also avoids final-chunk int overflow. */
        chunkStart += chunkCount;
    }

    if (active)
    {
        if (blockTaskOffsets[blockId + 1] - blockTaskOffsets[blockId] == 1)
        {
            /* This includes an empty block: the sole task writes exact zero. */
            output[gridIndex] = accum;
        }
        else
        {
            const size_t slot = (size_t)blockPartialOffsets[blockId]
                + taskId - (size_t)blockTaskOffsets[blockId];
            partial[slot * (size_t)blockSize + (size_t)lid] = accum;
        }
    }
}


__kernel void raw_dense_split_compact_reduce(
    __global const double *partial,
    __global const int *blockPartialOffsets,
    __global const int *splitBlockIds,
    __global double *output,
    int wavenumCount,
    int blockSize)
{
    const size_t lid = get_local_id(0);
    const int blockId = splitBlockIds[get_group_id(0)];
    const size_t gridIndex = (size_t)blockId * (size_t)blockSize + lid;
    if (gridIndex < (size_t)wavenumCount)
    {
        double accum = 0.0;
        const int slotEnd = blockPartialOffsets[blockId + 1];
        for (int slot = blockPartialOffsets[blockId]; slot < slotEnd; ++slot)
        {
            accum += partial[(size_t)slot * (size_t)blockSize + lid];
        }
        /* Only active lanes of split blocks are read; every such partial was
         * written by the first kernel, including any deliberately empty task. */
        output[gridIndex] = accum;
    }
}
