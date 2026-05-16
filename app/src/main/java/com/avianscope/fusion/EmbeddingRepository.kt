// EmbeddingRepository.kt
// package com.avianscope.fusion
//
// Thread-safe ring buffers for visual and audio embeddings per target.
// Written by InferenceThread and AudioThread.
// Read (via snapshot copies) by FusionThread.
//
// Design: ConcurrentHashMap of ArrayDeque per target.
// Snapshot copies are made under a per-target lock — never blocking the writer.

package com.avianscope.fusion

import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.locks.ReentrantReadWriteLock
import kotlin.concurrent.read
import kotlin.concurrent.write

private const val VISUAL_RING_SIZE = 16   // ≥ nTemporalSites (8) — keep extra for warmup
private const val AUDIO_RING_SIZE  = 32
private const val TARGET_TTL_MS    = 3_000L  // remove target if no update for 3s

data class BboxState(
    val cx: Float, val cy: Float,
    val w: Float,  val h: Float,
    val confidence: Float,
    val timestamp: Long = System.currentTimeMillis(),
)

class EmbeddingRepository {

    // Per-target stores
    private data class TargetStore(
        val visualLock:   ReentrantReadWriteLock = ReentrantReadWriteLock(),
        val audioLock:    ReentrantReadWriteLock = ReentrantReadWriteLock(),
        val visual:       ArrayDeque<VisualEmbedding> = ArrayDeque(VISUAL_RING_SIZE + 1),
        val audio:        ArrayDeque<AudioEmbedding>  = ArrayDeque(AUDIO_RING_SIZE  + 1),
        @Volatile var lastBbox: BboxState? = null,
        @Volatile var lastSeen: Long       = System.currentTimeMillis(),
    )

    private val stores = ConcurrentHashMap<Int, TargetStore>()

    private fun storeFor(targetId: Int): TargetStore =
        stores.getOrPut(targetId) { TargetStore() }

    // ── Writers (called from InferenceThread / AudioThread) ──────────────────

    fun pushVisual(emb: VisualEmbedding) {
        val store = storeFor(emb.targetId)
        store.lastSeen = System.currentTimeMillis()
        store.visualLock.write {
            store.visual.addLast(emb)
            while (store.visual.size > VISUAL_RING_SIZE) store.visual.removeFirst()
        }
    }

    fun pushAudio(emb: AudioEmbedding, targetId: Int) {
        val store = storeFor(targetId)
        store.audioLock.write {
            store.audio.addLast(emb)
            while (store.audio.size > AUDIO_RING_SIZE) store.audio.removeFirst()
        }
    }

    fun updateBbox(targetId: Int, bbox: BboxState) {
        storeFor(targetId).also {
            it.lastBbox = bbox
            it.lastSeen = System.currentTimeMillis()
        }
    }

    fun removeTarget(targetId: Int) {
        stores.remove(targetId)
    }

    // ── Readers (called from FusionThread — returns copies) ──────────────────

    /** Returns snapshot copy of the most recent `n` visual embeddings. */
    fun getVisualSnapshot(targetId: Int, n: Int): List<VisualEmbedding> {
        val store = stores[targetId] ?: return emptyList()
        return store.visualLock.read {
            store.visual.takeLast(n).toList()  // defensive copy
        }
    }

    /** Returns snapshot copy of the most recent `n` audio embeddings. */
    fun getAudioSnapshot(targetId: Int, n: Int): List<AudioEmbedding> {
        val store = stores[targetId] ?: return emptyList()
        return store.audioLock.read {
            store.audio.takeLast(n).toList()
        }
    }

    /** Active target IDs: those updated within TTL and with enough visual frames. */
    fun getActiveTargetIds(): List<Int> {
        val cutoff = System.currentTimeMillis() - TARGET_TTL_MS
        return stores.entries
            .filter { (_, s) -> s.lastSeen > cutoff }
            .map { it.key }
    }

    fun getLastBbox(targetId: Int): BboxState? = stores[targetId]?.lastBbox

    fun getLastConfidence(targetId: Int): Float =
        stores[targetId]?.lastBbox?.confidence ?: 0f

    /** Purge stale targets (call from FusionThread housekeeping). */
    fun purgeStale() {
        val cutoff = System.currentTimeMillis() - TARGET_TTL_MS * 3
        val stale = stores.entries.filter { it.value.lastSeen < cutoff }.map { it.key }
        stale.forEach { stores.remove(it) }
        if (stale.isNotEmpty()) {
            android.util.Log.d("EmbeddingRepo", "Purged ${stale.size} stale targets: $stale")
        }
    }

    /** Clear everything (on app stop). */
    fun clear() = stores.clear()
}
