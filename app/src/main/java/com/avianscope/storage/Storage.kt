// Storage.kt
// package com.avianscope.storage
//
// Room DB schema for AvianScope Phase 4.
// Append-only design — no UPDATE statements, ever.
// WAL mode enabled in AvianScopeDatabase.onCreate for concurrent reads.

package com.avianscope.storage

import androidx.room.*
import kotlinx.coroutines.flow.Flow

// ── Converters ────────────────────────────────────────────────────────────────
class Converters {
    @TypeConverter fun floatArrayToBlob(v: FloatArray?): ByteArray? =
        v?.let { arr ->
            val buf = java.nio.ByteBuffer.allocate(arr.size * 4).order(java.nio.ByteOrder.LITTLE_ENDIAN)
            arr.forEach { buf.putFloat(it) }
            buf.array()
        }

    @TypeConverter fun blobToFloatArray(b: ByteArray?): FloatArray? =
        b?.let { bytes ->
            val buf = java.nio.ByteBuffer.wrap(bytes).order(java.nio.ByteOrder.LITTLE_ENDIAN)
            FloatArray(bytes.size / 4) { buf.float }
        }
}

// ── BirdEvent ─────────────────────────────────────────────────────────────────
@Entity(tableName = "bird_events",
        indices = [Index("target_id"), Index("timestamp")])
data class BirdEvent(
    @PrimaryKey(autoGenerate = true)
    val id: Long = 0,

    @ColumnInfo(name = "target_id")   val targetId:   Int,
    @ColumnInfo(name = "timestamp")   val timestamp:  Long,     // Unix millis

    // Bounding box (normalised 0–1, centre format)
    @ColumnInfo(name = "loc_x")       val locX:       Float,
    @ColumnInfo(name = "loc_y")       val locY:       Float,
    @ColumnInfo(name = "loc_w")       val locW:       Float,
    @ColumnInfo(name = "loc_h")       val locH:       Float,

    @ColumnInfo(name = "motion_state")  val motionState:  String,  // MotionState.name
    @ColumnInfo(name = "confidence")    val confidence:   Float,
    @ColumnInfo(name = "chirp_linked")  val chirpLinked:  Boolean,

    // Embeddings stored as BLOB (little-endian float32)
    @ColumnInfo(name = "visual_embedding",  typeAffinity = ColumnInfo.BLOB)
    val visualEmbedding: FloatArray,                              // 128-dim

    @ColumnInfo(name = "fused_embedding",   typeAffinity = ColumnInfo.BLOB)
    val fusedEmbedding:  FloatArray?,                             // 256-dim, nullable

    @ColumnInfo(name = "audio_embedding",   typeAffinity = ColumnInfo.BLOB)
    val audioEmbedding:  FloatArray? = null,                      // 64-dim, nullable

    // TCOpt diagnostics
    @ColumnInfo(name = "tcopt_total_flops")       val tcoptTotalFlops:      Float = 0f,
    @ColumnInfo(name = "tcopt_peak_mem_mb")       val tcoptPeakMemMB:       Float = 0f,
    @ColumnInfo(name = "tcopt_composite_cost")    val tcoptCompositeCost:   Float = 0f,
    @ColumnInfo(name = "tcopt_path_find_ms")      val tcoptPathFindMs:      Long  = 0L,
    @ColumnInfo(name = "tcopt_temporal_algo")     val tcoptTemporalAlgo:    String = "",
    @ColumnInfo(name = "tcopt_crossmodal_algo")   val tcoptCrossModalAlgo:  String = "",

    @ColumnInfo(name = "crop_path")       val cropPath:     String? = null,
    @ColumnInfo(name = "species_guess")   val speciesGuess: String  = "unknown",
)

// ── ChirpEvent ────────────────────────────────────────────────────────────────
@Entity(tableName = "chirp_events",
        indices = [Index("target_id"), Index("timestamp")])
data class ChirpEvent(
    @PrimaryKey(autoGenerate = true)
    val id: Long = 0,

    @ColumnInfo(name = "target_id")     val targetId:    Int?,   // null = unassociated
    @ColumnInfo(name = "timestamp")     val timestamp:   Long,
    @ColumnInfo(name = "duration_ms")   val durationMs:  Int,
    @ColumnInfo(name = "peak_energy_db") val peakEnergyDb: Float,

    @ColumnInfo(name = "audio_embedding", typeAffinity = ColumnInfo.BLOB)
    val audioEmbedding: FloatArray,   // 64-dim
)

// ── DAOs ──────────────────────────────────────────────────────────────────────
@Dao
interface BirdEventDao {

    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun insert(event: BirdEvent): Long

    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun insertAll(events: List<BirdEvent>)

    // Timeline query: all events for a target in a time window, newest first
    @Query("""
        SELECT * FROM bird_events
        WHERE target_id = :targetId
          AND timestamp BETWEEN :fromMs AND :toMs
        ORDER BY timestamp DESC
    """)
    suspend fun getTimeline(targetId: Int, fromMs: Long, toMs: Long): List<BirdEvent>

    // All distinct target IDs seen in the last N milliseconds
    @Query("""
        SELECT DISTINCT target_id FROM bird_events
        WHERE timestamp > :sinceMs
        ORDER BY timestamp DESC
    """)
    suspend fun recentTargetIds(sinceMs: Long): List<Int>

    // Latest event per target (for timeline summary)
    @Query("""
        SELECT * FROM bird_events
        WHERE id IN (
            SELECT MAX(id) FROM bird_events GROUP BY target_id
        )
        ORDER BY timestamp DESC
        LIMIT :limit
    """)
    fun latestPerTarget(limit: Int = 20): Flow<List<BirdEvent>>

    // TCOpt stats: average savings in last N events (for HUD)
    @Query("""
        SELECT AVG(tcopt_total_flops), AVG(tcopt_peak_mem_mb)
        FROM bird_events
        WHERE id > (SELECT MAX(id) - :lastN FROM bird_events)
    """)
    suspend fun avgTCOptMetrics(lastN: Int = 50): AvgTCOptResult

    @Query("SELECT COUNT(*) FROM bird_events")
    suspend fun count(): Long

    @Query("DELETE FROM bird_events WHERE timestamp < :beforeMs")
    suspend fun purgeOlderThan(beforeMs: Long): Int
}

data class AvgTCOptResult(
    @ColumnInfo(name = "AVG(tcopt_total_flops)") val avgFlops: Float,
    @ColumnInfo(name = "AVG(tcopt_peak_mem_mb)")  val avgPeakMemMB: Float,
)

@Dao
interface ChirpEventDao {

    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun insert(event: ChirpEvent): Long

    @Query("""
        SELECT * FROM chirp_events
        WHERE timestamp BETWEEN :fromMs AND :toMs
        ORDER BY timestamp ASC
    """)
    suspend fun getInWindow(fromMs: Long, toMs: Long): List<ChirpEvent>

    @Query("""
        SELECT * FROM chirp_events
        WHERE target_id = :targetId
        ORDER BY timestamp DESC
        LIMIT :limit
    """)
    suspend fun forTarget(targetId: Int, limit: Int = 20): List<ChirpEvent>

    @Query("SELECT COUNT(*) FROM chirp_events WHERE timestamp > :sinceMs")
    fun chirpsPerMinuteFlow(sinceMs: Long): Flow<Int>
}

// ── Database ──────────────────────────────────────────────────────────────────
@Database(
    entities  = [BirdEvent::class, ChirpEvent::class],
    version   = 1,
    exportSchema = true,
)
@TypeConverters(Converters::class)
abstract class AvianScopeDatabase : RoomDatabase() {

    abstract fun birdEventDao(): BirdEventDao
    abstract fun chirpEventDao(): ChirpEventDao

    companion object {
        @Volatile private var INSTANCE: AvianScopeDatabase? = null

        fun getInstance(context: android.content.Context): AvianScopeDatabase =
            INSTANCE ?: synchronized(this) {
                INSTANCE ?: Room.databaseBuilder(
                    context.applicationContext,
                    AvianScopeDatabase::class.java,
                    "avianscope.db"
                )
                .setJournalMode(JournalMode.WRITE_AHEAD_LOGGING)   // WAL mode
                .fallbackToDestructiveMigration()                  // Phase 4: ok; add migrations in prod
                .build()
                .also { INSTANCE = it }
            }
    }
}
