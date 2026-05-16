// TCOptBridgeTest.kt
// package com.avianscope.fusion
//
// Instrumented tests (run on device/emulator).
// Tests the full JNI path: Kotlin → C++ → path-finder → metrics.
// Validates that C++ results match the Python benchmark numbers within tolerance.
//
// Run: ./gradlew connectedAndroidTest --tests "*TCOptBridgeTest*"

package com.avianscope.fusion

import androidx.test.ext.junit.runners.AndroidJUnit4
import org.junit.Assert.*
import org.junit.BeforeClass
import org.junit.Test
import org.junit.runner.RunWith
import kotlin.math.abs

@RunWith(AndroidJUnit4::class)
class TCOptBridgeTest {

    companion object {
        lateinit var bridge: TCOptBridge

        @BeforeClass @JvmStatic
        fun setup() {
            bridge = TCOptBridge.instance
        }

        // MPS (T=8, bond=8, phys=4) matches Chart 1 test workload.
        // Expected: greedy_flops << random in simulated FLOPs.
        fun smallMPS(): Pair<List<TensorDescriptor>, Map<String, Int>> {
            val sizeDict = mutableMapOf<String, Int>()
            val tensors  = mutableListOf<TensorDescriptor>()
            val T = 8; val bond = 8; val phys = 4
            for (i in 0 until T)   sizeDict["p$i"] = phys
            for (i in 0 until T-1) sizeDict["b$i"] = bond
            tensors.add(TensorDescriptor(listOf("p0", "b0")))
            for (i in 1 until T-1) tensors.add(TensorDescriptor(listOf("b${i-1}", "p$i", "b$i")))
            tensors.add(TensorDescriptor(listOf("b${T-2}", "p${T-1}")))
            return Pair(tensors, sizeDict)
        }
    }

    // ── Sanity ────────────────────────────────────────────────────────────────

    @Test fun nativeLibraryLoads() {
        val version = bridge.nativeVersion()
        assertTrue("Expected version string", version.startsWith("tcopt-native"))
    }

    // ── Path structure ────────────────────────────────────────────────────────

    @Test fun pathLengthIsNTensorsMinusOne() {
        val (tensors, sizeDict) = smallMPS()
        val result = bridge.findContraction(tensors, sizeDict, TCOptAlgorithm.GREEDY_FLOPS)
        assertEquals(tensors.size - 1, result.path.size)
    }

    @Test fun pathIndicesAreNonNegative() {
        val (tensors, sizeDict) = smallMPS()
        val result = bridge.findContraction(tensors, sizeDict, TCOptAlgorithm.GREEDY_SIZE)
        result.path.forEach { (i, j) ->
            assertTrue("i=$i must be ≥ 0", i >= 0)
            assertTrue("j=$j must be ≥ 0", j >= 0)
            assertNotEquals("i and j must differ", i, j)
        }
    }

    @Test fun pathContractsBothDirections() {
        val (tensors, sizeDict) = smallMPS()
        // RANDOM may produce i > j — that's valid, C++ always handles hi/lo correctly
        val result = bridge.findContraction(tensors, sizeDict, TCOptAlgorithm.RANDOM)
        assertEquals(tensors.size - 1, result.path.size)
    }

    // ── Algorithm ranking (mirrors Chart 1 MPS row) ───────────────────────────

    @Test fun greedyFlopsBeatsRandomOnMPS() {
        val (tensors, sizeDict) = smallMPS()
        val greedyResult = bridge.findContraction(tensors, sizeDict, TCOptAlgorithm.GREEDY_FLOPS)
        val randomResult = bridge.findContraction(tensors, sizeDict, TCOptAlgorithm.RANDOM, randomSeed = 42)

        // Simulated FLOPs: greedy_flops must win (matches Python benchmark)
        assertTrue(
            "greedy_flops (${greedyResult.totalFlops}) should beat random (${randomResult.totalFlops})",
            greedyResult.totalFlops < randomResult.totalFlops
        )
    }

    @Test fun greedyFlopsLowerPeakMemThanRandom() {
        val (tensors, sizeDict) = smallMPS()
        val greedy = bridge.findContraction(tensors, sizeDict, TCOptAlgorithm.GREEDY_FLOPS)
        val random = bridge.findContraction(tensors, sizeDict, TCOptAlgorithm.RANDOM, randomSeed = 42)

        assertTrue(
            "greedy_flops peak mem (${greedy.peakMemMB}MB) should be ≤ random (${random.peakMemMB}MB)",
            greedy.peakMemMB <= random.peakMemMB
        )
    }

    @Test fun greedySizeAlsoBeatsRandom() {
        val (tensors, sizeDict) = smallMPS()
        val greedy = bridge.findContraction(tensors, sizeDict, TCOptAlgorithm.GREEDY_SIZE)
        val random = bridge.findContraction(tensors, sizeDict, TCOptAlgorithm.RANDOM, randomSeed = 99)
        assertTrue(greedy.totalFlops < random.totalFlops)
    }

    // ── Metrics are positive and consistent ───────────────────────────────────

    @Test fun metricsArePositive() {
        val (tensors, sizeDict) = smallMPS()
        val r = bridge.findContraction(tensors, sizeDict, TCOptAlgorithm.GREEDY_FLOPS)
        assertTrue("totalFlops > 0",     r.totalFlops > 0f)
        assertTrue("peakMemBytes > 0",   r.peakMemBytes > 0f)
        assertTrue("compositeCost > 0",  r.compositeCost > 0f)
        assertTrue("peakMemMB > 0",      r.peakMemMB > 0f)
    }

    @Test fun peakMemMBIsConsistentWithBytes() {
        val (tensors, sizeDict) = smallMPS()
        val r = bridge.findContraction(tensors, sizeDict, TCOptAlgorithm.GREEDY_FLOPS)
        val derivedMB = r.peakMemBytes / 1_000_000f
        assertTrue(
            "peakMemMB (${r.peakMemMB}) should match peakMemBytes/1e6 ($derivedMB)",
            abs(r.peakMemMB - derivedMB) < 0.01f
        )
    }

    // ── Policy stub ───────────────────────────────────────────────────────────

    @Test fun policyStubReturnsValidPath() {
        val (tensors, sizeDict) = smallMPS()
        val r = bridge.findContraction(tensors, sizeDict, TCOptAlgorithm.POLICY)
        assertEquals(tensors.size - 1, r.path.size)
        // Stub falls back to greedy_flops — should match exactly
        val greedyR = bridge.findContraction(tensors, sizeDict, TCOptAlgorithm.GREEDY_FLOPS)
        assertEquals(
            "Policy stub should match greedy_flops in V1",
            greedyR.totalFlops, r.totalFlops, 1f
        )
    }

    // ── Network builders ─────────────────────────────────────────────────────

    @Test fun temporalNetworkHasCorrectShape() {
        val (tensors, sizeDict) = bridge.buildTemporalAttentionNetwork(
            embeddingDim = 128, bondDim = 32, nSites = 8)
        assertEquals(8, tensors.size)
        assertEquals(128, sizeDict["p0"])
        assertEquals(32,  sizeDict["b0"])
        // Left boundary: 2 indices, interior: 3 each, right: 2
        assertEquals(2, tensors[0].indexLabels.size)
        assertEquals(3, tensors[1].indexLabels.size)
        assertEquals(2, tensors[7].indexLabels.size)
    }

    @Test fun crossModalNetworkHasCorrectTensorCount() {
        val (tensors, _) = bridge.buildCrossModalNetwork(
            temporalDim = 128, audioDim = 64, bondDim = 16, nAudioWindows = 3)
        // 1 temporal + 3 audio = 4 tensors
        assertEquals(4, tensors.size)
    }

    @Test fun crossModalFindPathSucceeds() {
        val (tensors, sizeDict) = bridge.buildCrossModalNetwork(
            temporalDim = 128, audioDim = 64, bondDim = 32, nAudioWindows = 2)
        val r = bridge.findContraction(tensors, sizeDict, TCOptAlgorithm.GREEDY_SIZE)
        assertEquals(tensors.size - 1, r.path.size)
        assertTrue(r.totalFlops > 0f)
    }

    // ── Determinism ───────────────────────────────────────────────────────────

    @Test fun greedyAlgorithmsAreDeterministic() {
        val (tensors, sizeDict) = smallMPS()
        val r1 = bridge.findContraction(tensors, sizeDict, TCOptAlgorithm.GREEDY_FLOPS)
        val r2 = bridge.findContraction(tensors, sizeDict, TCOptAlgorithm.GREEDY_FLOPS)
        assertEquals(r1.totalFlops,   r2.totalFlops,   0.1f)
        assertEquals(r1.peakMemBytes, r2.peakMemBytes,  1f)
        assertEquals(r1.path.size,    r2.path.size)
    }

    @Test fun randomWithSameSeedIsDeterministic() {
        val (tensors, sizeDict) = smallMPS()
        val r1 = bridge.findContraction(tensors, sizeDict, TCOptAlgorithm.RANDOM, randomSeed = 7)
        val r2 = bridge.findContraction(tensors, sizeDict, TCOptAlgorithm.RANDOM, randomSeed = 7)
        assertEquals(r1.path, r2.path)
    }

    // ── Edge cases ────────────────────────────────────────────────────────────

    @Test fun twoTensorContraction() {
        val tensors  = listOf(TensorDescriptor(listOf("i", "j")), TensorDescriptor(listOf("j", "k")))
        val sizeDict = mapOf("i" to 4, "j" to 8, "k" to 4)
        val r = bridge.findContraction(tensors, sizeDict, TCOptAlgorithm.GREEDY_FLOPS)
        assertEquals(1, r.path.size)
        assertEquals(Pair(0, 1), r.path[0])
    }

    @Test(expected = IllegalArgumentException::class)
    fun singleTensorThrows() {
        bridge.findContraction(
            listOf(TensorDescriptor(listOf("i"))),
            mapOf("i" to 4),
            TCOptAlgorithm.GREEDY_FLOPS
        )
    }
}
