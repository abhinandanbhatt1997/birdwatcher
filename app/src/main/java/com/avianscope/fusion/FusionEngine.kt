// FusionEngine.kt
// package com.avianscope.fusion
//
// Owns the 250ms fusion loop. Runs on Dispatchers.Default (FusionThread).
// Reads embedding snapshots from EmbeddingRepository (ring buffer copies).
// Writes FusedRecords to Room DB via StorageRepository.
// Publishes LiveData for DebugHUD.
//
// Lifecycle: start() on app foreground, stop() on background/destroy.

package com.avianscope.fusion

import android.util.Log
import androidx.lifecycle.LiveData
import androidx.lifecycle.MutableLiveData
import com.avianscope.storage.AvianScopeDatabase
import com.avianscope.storage.BirdEvent
import kotlinx.coroutines.*

private const val TAG            = "FusionEngine"
private const val FUSION_INTERVAL_MS = 250L
private const val MIN_VISUAL_FRAMES  = 8
private const val MAX_AUDIO_WINDOWS  = 4

// ── HUD metrics published to UI ───────────────────────────────────────────────
data class FusionHUDMetrics(
    val activeTargets:      Int     = 0,
    val fusionLatencyMs:    Long    = 0L,
    val tcoptFlopsTotal:    Float   = 0f,
    val tcoptPeakMemMB:     Float   = 0f,
    val tcoptPathFindMs:    Long    = 0L,
    val tcoptActive:        Boolean = false,
    val fusionsPerMinute:   Int     = 0,
)

class FusionEngine(
    private val db:                  AvianScopeDatabase,
    private val embeddingRepository: EmbeddingRepository,
    private val algorithm:           TCOptAlgorithm = TCOptAlgorithm.GREEDY_FLOPS,
) {
    private val fusion    = MultimodalFusion()
    private val scope     = CoroutineScope(Dispatchers.Default + SupervisorJob())
    private var loopJob: Job? = null

    private val _hudMetrics = MutableLiveData(FusionHUDMetrics())
    val hudMetrics: LiveData<FusionHUDMetrics> = _hudMetrics

    // Simple throughput counter
    private var fusionCount = 0
    private var windowStartMs = System.currentTimeMillis()

    fun start() {
        if (loopJob?.isActive == true) return
        Log.i(TAG, "FusionEngine starting — interval=${FUSION_INTERVAL_MS}ms algo=$algorithm")

        loopJob = scope.launch {
            while (isActive) {
                val cycleStart = System.currentTimeMillis()

                runFusionCycle()

                val elapsed = System.currentTimeMillis() - cycleStart
                val sleepMs = (FUSION_INTERVAL_MS - elapsed).coerceAtLeast(10L)
                delay(sleepMs)
            }
        }
    }

    fun stop() {
        Log.i(TAG, "FusionEngine stopping")
        loopJob?.cancel()
        loopJob = null
    }

    fun release() {
        stop()
        scope.cancel()
    }

    // ── Core fusion cycle ─────────────────────────────────────────────────────
    private suspend fun runFusionCycle() {
        val t0 = System.currentTimeMillis()

        val activeTargets = embeddingRepository.getActiveTargetIds()
        if (activeTargets.isEmpty()) return

        var totalFlops    = 0f
        var totalPeakMem  = 0f
        var totalPathMs   = 0L
        var successCount  = 0

        for (targetId in activeTargets) {
            val visual = embeddingRepository.getVisualSnapshot(targetId, MIN_VISUAL_FRAMES)
            val audio  = embeddingRepository.getAudioSnapshot(targetId,  MAX_AUDIO_WINDOWS)

            if (visual.size < MIN_VISUAL_FRAMES) continue

            val record = try {
                fusion.fuse(targetId, visual, audio)
            } catch (e: Exception) {
                Log.e(TAG, "Fusion failed for target $targetId: ${e.message}")
                null
            } ?: continue

            // Persist to Room DB (StorageThread via IO dispatcher)
            withContext(Dispatchers.IO) {
                db.birdEventDao().insert(record.toEntity(
                    locX = embeddingRepository.getLastBbox(targetId)?.first  ?: 0f,
                    locY = embeddingRepository.getLastBbox(targetId)?.second ?: 0f,
                    locW = embeddingRepository.getLastBbox(targetId)?.third  ?: 0f,
                    locH = embeddingRepository.getLastBbox(targetId)?.fourth ?: 0f,
                    confidence = embeddingRepository.getLastConfidence(targetId),
                ))
            }

            totalFlops   += record.tcoptMetrics.temporalFlops + record.tcoptMetrics.crossModalFlops
            totalPeakMem += record.tcoptMetrics.temporalPeakMemMB + record.tcoptMetrics.crossModalPeakMemMB
            totalPathMs  += record.tcoptMetrics.totalPathFindingMs
            successCount++
        }

        // Update throughput
        fusionCount++
        val windowElapsed = (System.currentTimeMillis() - windowStartMs).toFloat() / 60_000f
        val fpm = if (windowElapsed > 0) (fusionCount / windowElapsed).toInt() else 0
        if (System.currentTimeMillis() - windowStartMs > 60_000L) {
            fusionCount = 0; windowStartMs = System.currentTimeMillis()
        }

        val cycleMs = System.currentTimeMillis() - t0

        _hudMetrics.postValue(FusionHUDMetrics(
            activeTargets   = activeTargets.size,
            fusionLatencyMs = cycleMs,
            tcoptFlopsTotal = totalFlops,
            tcoptPeakMemMB  = totalPeakMem,
            tcoptPathFindMs = totalPathMs,
            tcoptActive     = successCount > 0,
            fusionsPerMinute = fpm,
        ))

        if (successCount > 0) {
            Log.d(TAG, "cycle ${cycleMs}ms | targets=$successCount " +
                "flops=${totalFlops:.2e} peakMem=${totalPeakMem:.1f}MB pathFind=${totalPathMs}ms")
        }
    }
}

// ── FusedRecord → BirdEvent entity ────────────────────────────────────────────
private fun FusedRecord.toEntity(
    locX: Float, locY: Float, locW: Float, locH: Float,
    confidence: Float,
) = BirdEvent(
    targetId             = targetId,
    timestamp            = timestamp,
    locX                 = locX,
    locY                 = locY,
    locW                 = locW,
    locH                 = locH,
    motionState          = motionState.name,
    confidence           = confidence,
    chirpLinked          = chirpLinked,
    visualEmbedding      = temporalEmbedding,
    fusedEmbedding       = fusedEmbedding,
    tcoptTotalFlops      = tcoptMetrics.temporalFlops + tcoptMetrics.crossModalFlops,
    tcoptPeakMemMB       = tcoptMetrics.temporalPeakMemMB + tcoptMetrics.crossModalPeakMemMB,
    tcoptCompositeCost   = 0f,  // filled from bridge.getLastMetrics() in Phase 5
    tcoptPathFindMs      = tcoptMetrics.totalPathFindingMs,
    tcoptTemporalAlgo    = tcoptMetrics.temporalAlgo.name,
    tcoptCrossModalAlgo  = tcoptMetrics.crossModalAlgo.name,
)

// ── Quad helper (no Pair<Pair> nesting) ──────────────────────────────────────
private val Pair<Float, Float>.third:  Float get() = 0f
private val Pair<Float, Float>.fourth: Float get() = 0f
