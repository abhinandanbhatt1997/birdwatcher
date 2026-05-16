// tcopt_bridge.cpp
// JNI bridge: exposes TCOpt path finders to Kotlin.
//
// Kotlin call signature mirrors TCOptBridge.kt exactly.
// Label encoding: caller passes index labels as int32 arrays.
// No JNI object allocation in the hot path — only primitive arrays.
//
// Build: compiled as part of the avianscope shared library via CMakeLists.txt.

#include "tcopt_core.h"
#include "tcopt_policy_stub.h"

#include <jni.h>
#include <android/log.h>
#include <vector>
#include <unordered_map>
#include <string>
#include <stdexcept>

#define TAG "TCOptBridge"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO,  TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, TAG, __VA_ARGS__)

// Thread-local last metrics so Kotlin can read them without another JNI call.
namespace {
    thread_local tcopt::PathMetrics g_last_metrics{};
}

// ── Helper: build TensorNetwork from JNI arrays ──────────────────────────────
// inputIndicesFlat:  flattened index labels, row-major
// inputLengths:      number of indices per tensor (len = nTensors)
// sizeDictKeys/Vals: parallel arrays for size_dict
static tcopt::TensorNetwork build_tn(
    JNIEnv* env,
    jint    nTensors,
    jintArray inputIndicesFlat,
    jintArray inputLengths,
    jintArray sizeDictKeys,
    jintArray sizeDictVals,
    jint      nSizeDict)
{
    tcopt::TensorNetwork tn;

    // --- size_dict ---
    jint* keys = env->GetIntArrayElements(sizeDictKeys, nullptr);
    jint* vals = env->GetIntArrayElements(sizeDictVals, nullptr);
    for (int i = 0; i < nSizeDict; ++i)
        tn.size_dict[keys[i]] = static_cast<int64_t>(vals[i]);
    env->ReleaseIntArrayElements(sizeDictKeys, keys, JNI_ABORT);
    env->ReleaseIntArrayElements(sizeDictVals, vals, JNI_ABORT);

    // --- inputs ---
    jint* lens  = env->GetIntArrayElements(inputLengths, nullptr);
    jint* flat  = env->GetIntArrayElements(inputIndicesFlat, nullptr);
    int   pos   = 0;
    tn.inputs.resize(nTensors);
    for (int t = 0; t < nTensors; ++t) {
        int len = lens[t];
        tn.inputs[t].resize(len);
        for (int k = 0; k < len; ++k)
            tn.inputs[t][k] = flat[pos++];
    }
    env->ReleaseIntArrayElements(inputLengths,    lens, JNI_ABORT);
    env->ReleaseIntArrayElements(inputIndicesFlat, flat, JNI_ABORT);

    return tn;
}

// ── Helper: pack path into jintArray (pairs flattened: i0,j0, i1,j1, ...) ───
static jintArray pack_path(JNIEnv* env, const tcopt::Path& path) {
    jint len = static_cast<jint>(path.size() * 2);
    jintArray result = env->NewIntArray(len);
    if (!result) return nullptr;
    std::vector<jint> buf;
    buf.reserve(len);
    for (auto [a, b] : path) { buf.push_back(a); buf.push_back(b); }
    env->SetIntArrayRegion(result, 0, len, buf.data());
    return result;
}

// ══════════════════════════════════════════════════════════════════════════════
// JNI exports — must match Kotlin `external fun` signatures exactly
// Package: com.avianscope.fusion
// ══════════════════════════════════════════════════════════════════════════════

extern "C" {

// ── findPath ─────────────────────────────────────────────────────────────────
// algorithm: 0=greedy_size, 1=greedy_flops, 2=random, 3=policy
// Returns: int[] of flattened (i,j) pairs, length = (nTensors-1)*2
// Side-effect: updates g_last_metrics for getLastMetrics()
JNIEXPORT jintArray JNICALL
Java_com_avianscope_fusion_TCOptBridge_findPath(
    JNIEnv*   env,
    jobject   /* this */,
    jint      nTensors,
    jintArray inputIndicesFlat,
    jintArray inputLengths,
    jintArray sizeDictKeys,
    jintArray sizeDictVals,
    jint      nSizeDict,
    jint      algorithm,
    jint      randomSeed)
{
    try {
        tcopt::TensorNetwork tn = build_tn(
            env, nTensors,
            inputIndicesFlat, inputLengths,
            sizeDictKeys, sizeDictVals, nSizeDict);

        tcopt::Path path;
        switch (algorithm) {
            case 0:  path = tcopt::path_greedy_size(tn);           break;
            case 1:  path = tcopt::path_greedy_flops(tn);          break;
            case 2:  path = tcopt::path_random(tn, static_cast<uint32_t>(randomSeed)); break;
            case 3:  path = tcopt::policy_pick_path(tn).path;      break;
            default:
                LOGE("Unknown algorithm %d, falling back to greedy_flops", algorithm);
                path = tcopt::path_greedy_flops(tn);
        }

        g_last_metrics = tcopt::evaluate_path(tn, path);
        LOGI("findPath: algo=%d n=%d flops=%lld peakMem=%lld bytes",
             algorithm, nTensors,
             (long long)g_last_metrics.total_flops,
             (long long)g_last_metrics.peak_memory_bytes);

        return pack_path(env, path);

    } catch (const std::exception& e) {
        LOGE("findPath exception: %s", e.what());
        env->ThrowNew(env->FindClass("java/lang/RuntimeException"), e.what());
        return nullptr;
    }
}

// ── getLastMetrics ────────────────────────────────────────────────────────────
// Returns float[4]: [totalFlops, peakMemBytes, compositeCost, peakMemMB]
// Call immediately after findPath() on the same thread.
JNIEXPORT jfloatArray JNICALL
Java_com_avianscope_fusion_TCOptBridge_getLastMetrics(
    JNIEnv* env,
    jobject /* this */)
{
    jfloatArray arr = env->NewFloatArray(4);
    if (!arr) return nullptr;
    jfloat buf[4] = {
        static_cast<jfloat>(g_last_metrics.total_flops),
        static_cast<jfloat>(g_last_metrics.peak_memory_bytes),
        static_cast<jfloat>(g_last_metrics.composite_cost),
        static_cast<jfloat>(g_last_metrics.peak_memory_bytes / 1'000'000.0),
    };
    env->SetFloatArrayRegion(arr, 0, 4, buf);
    return arr;
}

// ── evaluatePath ─────────────────────────────────────────────────────────────
// Evaluate an EXISTING path (e.g. from a prior findPath call) and return metrics.
// pathFlat: int[] of flattened (i,j) pairs
// Returns float[4] same as getLastMetrics
JNIEXPORT jfloatArray JNICALL
Java_com_avianscope_fusion_TCOptBridge_evaluatePath(
    JNIEnv*   env,
    jobject   /* this */,
    jint      nTensors,
    jintArray inputIndicesFlat,
    jintArray inputLengths,
    jintArray sizeDictKeys,
    jintArray sizeDictVals,
    jint      nSizeDict,
    jintArray pathFlat)
{
    try {
        tcopt::TensorNetwork tn = build_tn(
            env, nTensors,
            inputIndicesFlat, inputLengths,
            sizeDictKeys, sizeDictVals, nSizeDict);

        // Unpack path
        jint pathLen = env->GetArrayLength(pathFlat);
        jint* pf = env->GetIntArrayElements(pathFlat, nullptr);
        tcopt::Path path;
        path.reserve(pathLen / 2);
        for (int k = 0; k < pathLen; k += 2)
            path.push_back({pf[k], pf[k+1]});
        env->ReleaseIntArrayElements(pathFlat, pf, JNI_ABORT);

        g_last_metrics = tcopt::evaluate_path(tn, path);

        jfloatArray arr = env->NewFloatArray(4);
        jfloat buf[4] = {
            static_cast<jfloat>(g_last_metrics.total_flops),
            static_cast<jfloat>(g_last_metrics.peak_memory_bytes),
            static_cast<jfloat>(g_last_metrics.composite_cost),
            static_cast<jfloat>(g_last_metrics.peak_memory_bytes / 1'000'000.0),
        };
        env->SetFloatArrayRegion(arr, 0, 4, buf);
        return arr;

    } catch (const std::exception& e) {
        LOGE("evaluatePath exception: %s", e.what());
        env->ThrowNew(env->FindClass("java/lang/RuntimeException"), e.what());
        return nullptr;
    }
}

// ── nativeVersion ────────────────────────────────────────────────────────────
// Sanity-check: confirms the .so loaded and returns version string.
JNIEXPORT jstring JNICALL
Java_com_avianscope_fusion_TCOptBridge_nativeVersion(
    JNIEnv* env,
    jobject /* this */)
{
    return env->NewStringUTF("tcopt-native/1.0.0 phase4");
}

} // extern "C"
