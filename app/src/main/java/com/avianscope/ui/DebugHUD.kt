// DebugHUD.kt
// package com.avianscope.ui
//
// Canvas-drawn debug overlay. Sits above the camera preview as a transparent
// SurfaceView layer. Updated at most 4× per second (HUD doesn't need 30fps).
//
// Call DebugHUD.update() from the UI thread after observing LiveData sources.
// Draws in onDraw() — no allocations in the draw path.

package com.avianscope.ui

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.Typeface
import android.util.AttributeSet
import android.view.View
import com.avianscope.fusion.FusionHUDMetrics
import kotlin.math.roundToInt

class DebugHUD @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
) : View(context, attrs) {

    // ── State (written on UI thread, read in onDraw) ──────────────────────────
    var fps:            Float = 0f
    var detectMs:       Long  = 0L
    var trackMs:        Long  = 0L
    var embedMs:        Long  = 0L
    var memoryMB:       Int   = 0
    var memCeilingMB:   Int   = 150
    var trackedTargets: Int   = 0
    var chirpsPerMin:   Int   = 0
    var thermalLabel:   String = "LIGHT"
    var fusionMetrics:  FusionHUDMetrics = FusionHUDMetrics()

    // ── Paints (allocated once) ───────────────────────────────────────────────
    private val bgPaint = Paint().apply {
        color = Color.argb(180, 0, 0, 0)
        style = Paint.Style.FILL
    }
    private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color     = Color.WHITE
        textSize  = 28f
        typeface  = Typeface.MONOSPACE
    }
    private val labelPaint = Paint(textPaint).apply {
        color    = Color.argb(200, 180, 180, 180)
        textSize = 24f
    }
    private val goodPaint  = Paint(textPaint).apply { color = Color.parseColor("#4CAF50") }
    private val warnPaint  = Paint(textPaint).apply { color = Color.parseColor("#FFC107") }
    private val errorPaint = Paint(textPaint).apply { color = Color.parseColor("#F44336") }
    private val tcoptPaint = Paint(textPaint).apply { color = Color.parseColor("#1DE9B6") }

    private val bgRect = RectF()
    private val PADDING = 20f
    private val LINE_H  = 34f

    // ── Draw ──────────────────────────────────────────────────────────────────
    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)

        val lines = buildLines()
        val textWidth = lines.maxOf { textPaint.measureText(it.text) }
        val hudW = textWidth + PADDING * 2
        val hudH = lines.size * LINE_H + PADDING * 2

        bgRect.set(PADDING, PADDING, PADDING + hudW, PADDING + hudH)
        canvas.drawRoundRect(bgRect, 12f, 12f, bgPaint)

        lines.forEachIndexed { i, line ->
            val x = PADDING * 2
            val y = PADDING + (i + 1) * LINE_H
            canvas.drawText(line.label, x, y, labelPaint)
            canvas.drawText(
                line.text,
                x + labelPaint.measureText(line.label),
                y,
                paintFor(line.level),
            )
        }
    }

    // ── Line builder ──────────────────────────────────────────────────────────
    private data class HUDLine(val label: String, val text: String, val level: Level)
    private enum class Level { NORMAL, GOOD, WARN, ERROR, TCOPT }

    private fun buildLines(): List<HUDLine> {
        val memPct = memoryMB.toFloat() / memCeilingMB
        val memLevel = when {
            memPct > 0.9f -> Level.ERROR
            memPct > 0.7f -> Level.WARN
            else          -> Level.NORMAL
        }
        val thermalLevel = when (thermalLabel) {
            "NONE", "LIGHT"   -> Level.GOOD
            "MODERATE"        -> Level.WARN
            "SEVERE", "CRITICAL" -> Level.ERROR
            else              -> Level.NORMAL
        }
        val fpsLevel = when {
            fps >= 25f -> Level.GOOD
            fps >= 15f -> Level.WARN
            else       -> Level.ERROR
        }
        val fm = fusionMetrics

        return listOf(
            HUDLine("FPS       ", "${fps.roundToInt()}",                    fpsLevel),
            HUDLine("Detect    ", "${detectMs}ms",                          Level.NORMAL),
            HUDLine("Track     ", "${trackMs}ms",                           Level.NORMAL),
            HUDLine("Embed     ", "${embedMs}ms",                           Level.NORMAL),
            HUDLine("Fusion    ", "${fm.fusionLatencyMs}ms",                Level.NORMAL),
            HUDLine("Memory    ", "${memoryMB}/${memCeilingMB}MB",          memLevel),
            HUDLine("Targets   ", "${trackedTargets}",                      Level.NORMAL),
            HUDLine("Chirps/m  ", "${chirpsPerMin}",                        Level.NORMAL),
            HUDLine("Thermal   ", thermalLabel,                             thermalLevel),
            HUDLine("TCOpt     ",
                if (fm.tcoptActive)
                    "✓ ${formatFlops(fm.tcoptFlopsTotal)} | ${fm.tcoptPeakMemMB.roundToInt()}MB saved"
                else "waiting",
                if (fm.tcoptActive) Level.TCOPT else Level.NORMAL),
            HUDLine("PathFind  ", "${fm.tcoptPathFindMs}ms",                Level.TCOPT),
        )
    }

    private fun paintFor(level: Level) = when (level) {
        Level.NORMAL -> textPaint
        Level.GOOD   -> goodPaint
        Level.WARN   -> warnPaint
        Level.ERROR  -> errorPaint
        Level.TCOPT  -> tcoptPaint
    }

    private fun formatFlops(f: Float): String = when {
        f >= 1e9f  -> "${"%.1f".format(f / 1e9f)}G FLOPs"
        f >= 1e6f  -> "${"%.1f".format(f / 1e6f)}M FLOPs"
        f >= 1e3f  -> "${"%.1f".format(f / 1e3f)}K FLOPs"
        else       -> "${f.roundToInt()} FLOPs"
    }

    // ── Public update (call from UI thread via LiveData observer) ─────────────
    fun update(
        fps:            Float,
        detectMs:       Long,
        trackMs:        Long,
        embedMs:        Long,
        memoryMB:       Int,
        trackedTargets: Int,
        chirpsPerMin:   Int,
        thermalLabel:   String,
        fusionMetrics:  FusionHUDMetrics,
    ) {
        this.fps            = fps
        this.detectMs       = detectMs
        this.trackMs        = trackMs
        this.embedMs        = embedMs
        this.memoryMB       = memoryMB
        this.trackedTargets = trackedTargets
        this.chirpsPerMin   = chirpsPerMin
        this.thermalLabel   = thermalLabel
        this.fusionMetrics  = fusionMetrics
        invalidate()
    }
}
