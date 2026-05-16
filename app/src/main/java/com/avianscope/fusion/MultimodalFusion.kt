// MultimodalFusion.kt
// package com.avianscope.fusion
//
// Runs every 250ms per active tracked target.
// Two-stage TCOpt-optimised pipeline:
//   Stage 1 — Temporal attention:  MPS over T visual embeddings → 128-dim summary
//   Stage 2 — Cross-modal fusion:  temporal + k audio embeddings → 256-dim fused
//
// Threading: called from FusionThread (NORMAL priority coroutine dispatcher).
// Never touches UI thread or InferenceThread directly — consumes copies.

package com.avianscope.fusion

import android.util.Log
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlin.math.sqrt

private const val TAG = "MultimodalFusion"

// ── Embedding records passed in from ring buffers ─────────────────────────────
data class VisualEmbedding(
    val targetId:  Int,
    val frameId:   Long,
    val timestamp: Long,          // System.currentTimeMillis()
    val vector:    FloatArray,    // 128-dim L2-normalised
)

data class AudioEmbedding(
    val timestamp: Long,
    val vector:    FloatArray,    // 64-dim L2-normalised
    val chirpLinked: Boolean,
)

// ── Output of one fusion pass ─────────────────────────────────────────────────
data class FusedRecord(
    val targetId:         Int,
    val timestamp:        Long,
    val fusedEmbedding:   FloatArray,     // 256-dim
    val temporalEmbedding: FloatArray,    // 128-dim (intermediate, useful for debug)
    val motionState:      MotionState,
    val chirpLinked:      Boolean,
    // TCOpt diagnostics (written to DebugHUD and Room DB)
    val tcoptMetrics:     TCOptMetrics,
)

data class TCOptMetrics(
    val temporalAlgo:       TCOptAlgorithm,
    val temporalFlops:      Float,
    val temporalPeakMemMB:  Float,
    val crossModalAlgo:     TCOptAlgorithm,
    val crossModalFlops:    Float,
    val crossModalPeakMemMB: Float,
    val totalPathFindingMs: Long,
)

enum class MotionState { PERCHING, HOPPING, SHORT_FLIGHT, HOVERING, UNKNOWN }

// ── MultimodalFusion ──────────────────────────────────────────────────────────
class MultimodalFusion(
    // Tunable config — defaults match benchmark-optimal settings
    private val embeddingDim:   Int = 128,
    private val audioDim:       Int = 64,
    private val bondDim:        Int = 32,
    private val nTemporalSites: Int = 8,   // T — must match ring buffer size
    private val maxAudioWindows: Int = 4,

    // Algorithm selection per stage — matches Chart 1 findings:
    //   MPS (temporal):     greedy_flops wins
    //   ER  (cross-modal):  greedy_size wins
    private val temporalAlgo:   TCOptAlgorithm = TCOptAlgorithm.GREEDY_FLOPS,
    private val crossModalAlgo: TCOptAlgorithm = TCOptAlgorithm.GREEDY_SIZE,
) {
    private val bridge = TCOptBridge.instance

    // Pre-built network descriptors (fixed structure per config — computed once)
    private val temporalNetwork by lazy {
        bridge.buildTemporalAttentionNetwork(embeddingDim, bondDim, nTemporalSites)
    }

    // ── Primary entry point ───────────────────────────────────────────────────
    /**
     * Fuse visual + audio embeddings for one target.
     * Call from FusionThread only. Returns null if insufficient data.
     *
     * @param visual  Snapshot of visual embedding ring buffer (most-recent T frames)
     * @param audio   Snapshot of audio embedding ring buffer (recent k windows)
     */
    suspend fun fuse(
        targetId: Int,
        visual:   List<VisualEmbedding>,
        audio:    List<AudioEmbedding>,
    ): FusedRecord? = withContext(Dispatchers.Default) {

        if (visual.size < nTemporalSites) {
            Log.d(TAG, "target $targetId: only ${visual.size}/$nTemporalSites visual frames, skipping")
            return@withContext null
        }

        val t0 = System.currentTimeMillis()

        // ── Stage 1: Temporal attention (MPS) ────────────────────────────────
        val temporalResult = runTemporalAttention(visual.takeLast(nTemporalSites))
        val temporalPathMs = System.currentTimeMillis() - t0

        // ── Stage 2: Cross-modal fusion (ER-like) ─────────────────────────────
        val audioWindows = audio.takeLast(maxAudioWindows)
        val crossResult = if (audioWindows.isNotEmpty()) {
            runCrossModalFusion(temporalResult.embedding, audioWindows)
        } else {
            // No audio: pad temporal embedding to 256-dim with zeros
            CrossModalOutput(
                fused     = temporalResult.embedding.copyOf(256),
                tcoptResult = null,
            )
        }

        val totalMs = System.currentTimeMillis() - t0

        // ── Motion state from temporal delta ─────────────────────────────────
        val motionState = classifyMotion(visual)
        val chirpLinked = audioWindows.any { it.chirpLinked }

        Log.d(TAG, "target $targetId fused in ${totalMs}ms " +
            "tempFlops=${temporalResult.tcopt.totalFlops:.2e} " +
            "tempMem=${temporalResult.tcopt.peakMemMB:.1f}MB")

        FusedRecord(
            targetId          = targetId,
            timestamp         = System.currentTimeMillis(),
            fusedEmbedding    = crossResult.fused,
            temporalEmbedding = temporalResult.embedding,
            motionState       = motionState,
            chirpLinked       = chirpLinked,
            tcoptMetrics = TCOptMetrics(
                temporalAlgo        = temporalAlgo,
                temporalFlops       = temporalResult.tcopt.totalFlops,
                temporalPeakMemMB   = temporalResult.tcopt.peakMemMB,
                crossModalAlgo      = crossModalAlgo,
                crossModalFlops     = crossResult.tcoptResult?.totalFlops ?: 0f,
                crossModalPeakMemMB = crossResult.tcoptResult?.peakMemMB ?: 0f,
                totalPathFindingMs  = totalMs,
            )
        )
    }

    // ── Stage 1 internals ─────────────────────────────────────────────────────
    private data class TemporalOutput(
        val embedding:  FloatArray,
        val tcopt:      ContractionResult,
    )

    private fun runTemporalAttention(frames: List<VisualEmbedding>): TemporalOutput {
        val (tensors, sizeDict) = temporalNetwork

        // Find optimal contraction path (TCOpt — ~1ms at n=8)
        val tcopt = bridge.findContraction(tensors, sizeDict, temporalAlgo)

        // Execute contraction: simulate MPS contraction via weighted average
        // along the optimal path order.
        // NOTE: In production Phase 5, replace with actual einsum execution
        // via TFLite custom op or NNAPI matmul chains following tcopt.path.
        // For Phase 4 validation: verify path + metrics are correct, use
        // softmax-weighted mean as placeholder output.
        val embedding = contractMPSSimulated(frames, tcopt.path)

        return TemporalOutput(embedding, tcopt)
    }

    // Simulated MPS contraction: follows the path order to determine
    // which frames are "attended to" first, then applies softmax weighting.
    // Replace with real NNAPI einsum execution in Phase 5.
    private fun contractMPSSimulated(
        frames: List<VisualEmbedding>,
        path: List<Pair<Int, Int>>,
    ): FloatArray {
        // Use path to derive attention weights: earlier contractions in path
        // get higher weights (they were selected as lowest-cost first)
        val weights = FloatArray(frames.size) { 1f }
        path.forEachIndexed { step, (i, j) ->
            // Tensors contracted early get mild preference
            val idx = if (i < frames.size) i else j % frames.size
            weights[idx] += (path.size - step).toFloat() * 0.1f
        }

        // Softmax normalisation
        val maxW = weights.max()
        val expW = FloatArray(weights.size) { Math.exp((weights[it] - maxW).toDouble()).toFloat() }
        val sumW = expW.sum()
        val normW = FloatArray(expW.size) { expW[it] / sumW }

        // Weighted sum of embedding vectors
        val out = FloatArray(embeddingDim)
        frames.forEachIndexed { t, frame ->
            frame.vector.forEachIndexed { d, v -> out[d] += normW[t] * v }
        }
        return l2Normalize(out)
    }

    // ── Stage 2 internals ─────────────────────────────────────────────────────
    private data class CrossModalOutput(
        val fused:       FloatArray,
        val tcoptResult: ContractionResult?,
    )

    private fun runCrossModalFusion(
        temporalEmb: FloatArray,
        audioWindows: List<AudioEmbedding>,
    ): CrossModalOutput {
        val nAudio = audioWindows.size.coerceAtMost(maxAudioWindows)

        val (tensors, sizeDict) = bridge.buildCrossModalNetwork(
            temporalDim   = embeddingDim,
            audioDim      = audioDim,
            bondDim       = bondDim,
            nAudioWindows = nAudio,
        )

        val tcopt = bridge.findContraction(tensors, sizeDict, crossModalAlgo)

        // Simulated cross-modal contraction: concat + project to 256-dim
        // Replace with real NNAPI matmul in Phase 5.
        val audioMean = FloatArray(audioDim)
        audioWindows.take(nAudio).forEach { aw ->
            aw.vector.forEachIndexed { d, v -> audioMean[d] += v / nAudio }
        }

        // Pad/concat to 256-dim output: [temporal(128) || audio(128 padded)]
        val fused = FloatArray(256)
        temporalEmb.copyInto(fused, destinationOffset = 0)
        audioMean.copyInto(fused,   destinationOffset = embeddingDim,
            endIndex = minOf(audioDim, 256 - embeddingDim))

        return CrossModalOutput(l2Normalize(fused), tcopt)
    }

    // ── Motion state classifier ────────────────────────────────────────────────
    // Heuristic from bbox velocity across recent frames.
    // Replace with learned classifier in Phase 5.
    private fun classifyMotion(frames: List<VisualEmbedding>): MotionState {
        if (frames.size < 2) return MotionState.UNKNOWN
        // Placeholder: in production, compare bbox centres across frames
        // using the TrackedTarget.velocity Kalman state.
        return MotionState.PERCHING
    }

    // ── Utilities ─────────────────────────────────────────────────────────────
    private fun l2Normalize(v: FloatArray): FloatArray {
        val norm = sqrt(v.map { it * it }.sum())
        return if (norm > 1e-8f) FloatArray(v.size) { v[it] / norm } else v
    }
}
