// TCOptBridge.kt
// package com.avianscope.fusion
//
// JNI bridge to the TCOpt native library.
// Handles all label encoding (String → Int) so callers work with
// readable string index labels; C++ works with compact int32 IDs.
//
// Thread safety: findPath() is thread-safe (thread-local metrics in C++).
// Singleton load of the .so via companion object init block.

package com.avianscope.fusion

import android.util.Log

// ── Algorithm selector ────────────────────────────────────────────────────────
enum class TCOptAlgorithm(val code: Int) {
    GREEDY_SIZE(0),    // minimise output tensor size — best on cross-modal fusion
    GREEDY_FLOPS(1),   // minimise per-step FLOPs — best on temporal attention (MPS)
    RANDOM(2),         // floor baseline — use only for HUD A/B comparison
    POLICY(3),         // learned policy stub — falls back to greedy_flops in V1
}

// ── Input tensor descriptor ────────────────────────────────────────────────────
data class TensorDescriptor(
    val indexLabels: List<String>  // e.g. ["b0", "p1", "b1"] for an MPS site tensor
)

// ── Contraction path + metrics returned to Kotlin ────────────────────────────
data class ContractionResult(
    // path[k] = Pair(i, j): contract tensor i with tensor j at step k
    // Indices refer to the *current* tensor list (shrinks by 1 each step)
    val path: List<Pair<Int, Int>>,
    val totalFlops: Float,        // simulated total FLOPs
    val peakMemBytes: Float,      // simulated peak memory in bytes
    val compositeCost: Float,     // alpha*flops + beta*mem + gamma*comm
    val peakMemMB: Float,         // convenience: peakMemBytes / 1e6
    val algorithmUsed: TCOptAlgorithm,
    val durationMs: Long,         // wall-clock path-finding time (not execution)
)

// ── TCOptBridge singleton ─────────────────────────────────────────────────────
class TCOptBridge private constructor() {

    // ── JNI declarations ─────────────────────────────────────────────────────
    private external fun findPath(
        nTensors: Int,
        inputIndicesFlat: IntArray,
        inputLengths: IntArray,
        sizeDictKeys: IntArray,
        sizeDictVals: IntArray,
        nSizeDict: Int,
        algorithm: Int,
        randomSeed: Int,
    ): IntArray

    private external fun getLastMetrics(): FloatArray   // [flops, peakBytes, composite, peakMB]

    private external fun evaluatePath(
        nTensors: Int,
        inputIndicesFlat: IntArray,
        inputLengths: IntArray,
        sizeDictKeys: IntArray,
        sizeDictVals: IntArray,
        nSizeDict: Int,
        pathFlat: IntArray,
    ): FloatArray

    external fun nativeVersion(): String

    companion object {
        private const val TAG = "TCOptBridge"

        val instance: TCOptBridge by lazy {
            System.loadLibrary("tcopt")
            Log.i(TAG, "libtcopt.so loaded")
            TCOptBridge()
        }
    }

    // ── Label encoder ─────────────────────────────────────────────────────────
    // Maps String labels → Int IDs, consistent within one findContraction call.
    private fun encodeLabels(
        tensors: List<TensorDescriptor>,
        sizeDict: Map<String, Int>,
    ): Triple<IntArray, IntArray, Pair<IntArray, IntArray>> {
        // Build a stable label → id mapping
        val allLabels = (tensors.flatMap { it.indexLabels } + sizeDict.keys).toSortedSet()
        val labelToId = allLabels.withIndex().associate { (i, l) -> l to i }

        // inputIndicesFlat + inputLengths
        val flat    = tensors.flatMap { t -> t.indexLabels.map { labelToId[it]!! } }.toIntArray()
        val lengths = tensors.map { it.indexLabels.size }.toIntArray()

        // size_dict arrays (parallel)
        val sdKeys  = sizeDict.keys.map { labelToId[it]!! }.toIntArray()
        val sdVals  = sizeDict.values.toIntArray()

        return Triple(flat, lengths, Pair(sdKeys, sdVals))
    }

    // ── Primary API ───────────────────────────────────────────────────────────
    /**
     * Find the optimal contraction path for a tensor network.
     *
     * @param tensors    List of tensor descriptors (index labels per tensor)
     * @param sizeDict   Dimension of each index label
     * @param algorithm  Which path finder to use (default: GREEDY_FLOPS for MPS)
     * @param randomSeed Only used when algorithm == RANDOM
     *
     * Example — temporal attention MPS (T=8, bond=32, phys=128):
     *   tensors = [
     *     TensorDescriptor(["p0", "b0"]),           // left boundary
     *     TensorDescriptor(["b0", "p1", "b1"]),     // interior ×6
     *     ...
     *     TensorDescriptor(["b6", "p7"]),            // right boundary
     *   ]
     *   sizeDict = mapOf("p0"..p7 to 128, "b0".."b6" to 32)
     */
    fun findContraction(
        tensors: List<TensorDescriptor>,
        sizeDict: Map<String, Int>,
        algorithm: TCOptAlgorithm = TCOptAlgorithm.GREEDY_FLOPS,
        randomSeed: Int = 42,
    ): ContractionResult {
        require(tensors.size >= 2) { "Need at least 2 tensors to contract" }

        val t0 = System.currentTimeMillis()

        val (flat, lengths, sdPair) = encodeLabels(tensors, sizeDict)
        val (sdKeys, sdVals) = sdPair

        val pathFlat = findPath(
            nTensors         = tensors.size,
            inputIndicesFlat = flat,
            inputLengths     = lengths,
            sizeDictKeys     = sdKeys,
            sizeDictVals     = sdVals,
            nSizeDict        = sdKeys.size,
            algorithm        = algorithm.code,
            randomSeed       = randomSeed,
        )

        val metrics = getLastMetrics()
        val elapsed = System.currentTimeMillis() - t0

        // Unpack flat path array into List<Pair<Int,Int>>
        val path = (pathFlat.indices step 2).map { k ->
            Pair(pathFlat[k], pathFlat[k + 1])
        }

        return ContractionResult(
            path            = path,
            totalFlops      = metrics[0],
            peakMemBytes    = metrics[1],
            compositeCost   = metrics[2],
            peakMemMB       = metrics[3],
            algorithmUsed   = algorithm,
            durationMs      = elapsed,
        )
    }

    // ── Convenience builders for the two primary network shapes ───────────────

    /**
     * Build an MPS tensor network for temporal attention over visual embeddings.
     * Used in fusion stage: T visual embeddings as MPS sites.
     *
     * @param embeddingDim  Dimension of each visual embedding (e.g. 128)
     * @param bondDim       Attention bond dimension (e.g. 32)
     * @param nSites        Number of timesteps T (e.g. 8)
     */
    fun buildTemporalAttentionNetwork(
        embeddingDim: Int = 128,
        bondDim: Int      = 32,
        nSites: Int       = 8,
    ): Pair<List<TensorDescriptor>, Map<String, Int>> {
        val sizeDict = mutableMapOf<String, Int>()
        val tensors  = mutableListOf<TensorDescriptor>()

        // Physical indices: p0..p_{T-1} — the embedding dimensions
        // Bond indices:    b0..b_{T-2} — the attention bandwidth
        for (i in 0 until nSites) sizeDict["p$i"] = embeddingDim
        for (i in 0 until nSites - 1) sizeDict["b$i"] = bondDim

        // Left boundary: (p0, b0)
        tensors.add(TensorDescriptor(listOf("p0", "b0")))

        // Interior sites: (b_{i-1}, p_i, b_i)
        for (i in 1 until nSites - 1) {
            tensors.add(TensorDescriptor(listOf("b${i-1}", "p$i", "b$i")))
        }

        // Right boundary: (b_{T-2}, p_{T-1})
        tensors.add(TensorDescriptor(listOf("b${nSites-2}", "p${nSites-1}")))

        return Pair(tensors, sizeDict)
    }

    /**
     * Build an Erdős-Rényi-like network for cross-modal fusion.
     * 1 temporal embedding + k audio embeddings, with shared bond dims.
     *
     * @param temporalDim  Temporal embedding dimension (e.g. 128)
     * @param audioDim     Audio embedding dimension (e.g. 64)
     * @param bondDim      Shared bond dimension between temporal and audio (e.g. 32)
     * @param nAudioWindows Number of audio windows to fuse (e.g. 2–4)
     */
    fun buildCrossModalNetwork(
        temporalDim: Int    = 128,
        audioDim: Int       = 64,
        bondDim: Int        = 32,
        nAudioWindows: Int  = 2,
    ): Pair<List<TensorDescriptor>, Map<String, Int>> {
        val sizeDict = mutableMapOf<String, Int>()
        val tensors  = mutableListOf<TensorDescriptor>()

        // Temporal embedding: has private dim "t_priv" + bond dims to each audio
        val temporalPrivDim = temporalDim - bondDim * nAudioWindows
        require(temporalPrivDim > 0) {
            "temporalDim ($temporalDim) too small for $nAudioWindows audio bonds at bondDim=$bondDim"
        }

        sizeDict["t_priv"] = temporalPrivDim
        val temporalLabels = mutableListOf("t_priv")

        for (k in 0 until nAudioWindows) {
            val bondLabel  = "tb$k"   // temporal↔audio bond
            val audioPriv  = "a${k}_priv"
            val audioBond  = bondLabel

            sizeDict[bondLabel] = bondDim
            sizeDict[audioPriv] = audioDim - bondDim

            temporalLabels.add(bondLabel)
            // Audio tensor k: private dim + bond to temporal
            tensors.add(TensorDescriptor(listOf(audioPriv, audioBond)))
        }

        // Add temporal tensor first (index 0)
        tensors.add(0, TensorDescriptor(temporalLabels))

        return Pair(tensors, sizeDict)
    }
}
