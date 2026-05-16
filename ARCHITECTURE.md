# AvianScope — Local Multimodal Bird Observation System
## Architecture & Implementation Blueprint

---

## 1. What this is

A fully on-device Android app that continuously observes birds through camera and
microphone, tracks them over time with persistent IDs, records chirp events, builds
synchronized audio-visual embeddings, and stores behavioral timelines — all locally.

TCOpt is integrated as a contraction path optimizer specifically for the temporal
attention layer (MPS-like chain structure over embedding sequences) and the
multimodal fusion layer (dense cross-modal tensor contractions). It does NOT touch
the CNN backbone, Kalman filter, or audio capture pipeline.

---

## 2. Benchmark-grounded TCOpt placement

From the two benchmark charts:

  Chart 1 (3-workload sweep, n=8-10, 8 runs):
    - MPS (sites=10, bond=8): random=6.18ms, TCOpt greedy=2.55ms  → 2.4× wall-clock
    - ErdosRenyi (n=8, p=0.4): random=5.99ms, TCOpt greedy=2.65ms → 2.3× wall-clock
    - Random (n=8): random=2.42ms, TCOpt greedy=1.29ms             → 1.9× wall-clock
    - Simulated FLOPs: 100-1000× reduction on structured workloads

  Chart 2 (single random network, n=8, tighter workload):
    - All algorithms cluster at 1.35-1.41ms (CPU dispatch floor dominates)
    - FLOPs reduced 94× (1.6e3 vs 1.5e5) but wall-clock savings are modest
    - Lesson: TCOpt wins on memory savings + sustained stability more than
      raw latency on small networks at this batch size

  App consequence:
    - Use TCOpt for: temporal attention (MPS structure, T=8-16 timesteps),
      multimodal fusion (ER-like, 6-10 tensors), embedding aggregation
    - Skip TCOpt for: single-frame CNN inference, Kalman state update,
      audio STFT (no meaningful contraction to optimize)
    - Primary TCOpt benefit on-device: PEAK MEMORY REDUCTION (4-67×),
      not raw speed. Critical for sustained 30-min+ runtime on 12GB Pixel 7 Pro.

---

## 3. Module Map

```
AvianScope/
├── app/src/main/java/com/avianscope/
│   ├── core/
│   │   ├── AppState.kt               # Global state, mode enum, lifecycle
│   │   ├── ThermalMonitor.kt         # PowerManager thermal status polling
│   │   └── MemoryGuard.kt            # ActivityManager memory watermarks
│   │
│   ├── vision/
│   │   ├── CameraController.kt       # Camera2 API, YUV_420_888 capture
│   │   ├── BirdDetector.kt           # YOLOv8n TFLite, 320×320 input
│   │   ├── Detection.kt              # data class: bbox, confidence, frameId
│   │   └── EmbeddingExtractor.kt     # MobileNetV3-Small TFLite, 224×224
│   │
│   ├── tracking/
│   │   ├── MultiTargetTracker.kt     # IoU + embedding re-ID, Kalman state
│   │   ├── TrackedTarget.kt          # id, bbox, state, embedding history
│   │   └── TargetLock.kt            # Mode 2 grounding + lock logic
│   │
│   ├── audio/
│   │   ├── AudioCapture.kt           # AudioRecord, 22050 Hz, 512 hop
│   │   ├── SpectrogramExtractor.kt   # Mel spectrogram → embedding (TFLite)
│   │   └── ChirpDetector.kt          # Energy threshold + mel band heuristic
│   │
│   ├── fusion/
│   │   ├── MultimodalFusion.kt       # Temporal attention + cross-modal fusion
│   │   ├── TCOptBridge.kt            # JNI bridge to TCOpt native layer
│   │   └── EmbeddingRecord.kt        # Synchronized V+A embedding at timestamp
│   │
│   ├── storage/
│   │   ├── TimelineStore.kt          # Room DB, append-only, WAL mode
│   │   ├── BirdEvent.kt              # Entity: target_id, motion_state, audio_emb, ...
│   │   └── CropManager.kt            # Disk: compressed JPEG crops per target
│   │
│   ├── ui/
│   │   ├── OverlayView.kt            # SurfaceView: bounding boxes + debug HUD
│   │   ├── ObserveFragment.kt        # Mode 1 UI
│   │   ├── TrackFragment.kt          # Mode 2 UI (NL query input)
│   │   └── TimelineFragment.kt       # Mode 3 UI (behavioral timeline)
│   │
│   └── debug/
│       ├── DebugHUD.kt               # FPS, latency, memory, TCOpt metrics
│       └── TensorGraphView.kt        # Optional: live tensor network visualizer
│
├── app/src/main/cpp/
│   ├── tcopt_bridge.cpp              # JNI: exposes TCOpt path optimizer
│   ├── contraction_executor.cpp      # NNAPI-accelerated einsum executor
│   └── CMakeLists.txt
│
└── app/src/main/assets/
    ├── yolov8n_birds_320_int8.tflite  # Detection model (4.2MB)
    ├── mobilenet_v3s_emb_224_int8.tflite  # Visual embedding (2.1MB)
    └── mel_emb_int8.tflite            # Audio embedding (1.8MB)
```

---

## 4. Pipeline Stages

### Stage A: Vision (Camera → Detections)
```
Camera2 (YUV_420_888, 1080p@30fps)
  → Frame queue (ring buffer, 3 slots, drop if full — never block camera)
  → Resize to 320×320 (libyuv, GPU)
  → YOLOv8n-Birds TFLite (NNAPI delegate, INT8)
  → NMS threshold 0.45, max 8 detections
  → Detection{frameId, bbox, confidence}
  → [Pass to Tracker]
```
Target: <12ms per frame at 320×320 INT8 with NNAPI on Pixel 7 Pro.

### Stage B: Tracking (Detections → TrackedTargets)
```
Hungarian assignment (IoU + cosine distance on 128-dim embeddings)
  → Kalman predict → associate → update
  → max_disappeared = 45 frames (1.5s at 30fps)
  → On new track: assign persistent ID, init embedding buffer (ring, 16 slots)
  → On lock (Mode 2): pin target, suppress others in overlay
  → TrackedTarget{id, bbox, velocity, embeddingHistory[16]}
```
Runs on CPU worker thread. Target: <2ms per frame.

### Stage C: Embedding Extraction (async, every 4th frame)
```
Crop + resize to 224×224 (GPU)
  → MobileNetV3-Small TFLite (NNAPI, INT8) → 128-dim visual embedding
  → Push to target.embeddingHistory ring buffer
  → Store EmbeddingRecord{frameId, targetId, visualEmb, timestamp}
```
Every 4th frame = 7.5 Hz extraction rate = 8 embeddings per 1.06s window.
This gives an MPS-like chain of T=8 embeddings — exactly the structure
where TCOpt shows 2.4× latency + large memory reduction (Chart 1, MPS row).

### Stage D: Audio (parallel thread)
```
AudioRecord (22050 Hz, CHANNEL_IN_MONO, 512-sample hop)
  → Mel spectrogram (128 mels, 64 frames)
  → Mel-Emb TFLite → 64-dim audio embedding
  → Energy threshold + mel band heuristic → ChirpEvent{timestamp, duration, targetId}
  → Ring buffer of last 32 audio embeddings (per target, associated by timestamp)
```
Target: <8ms per 512-sample hop (23ms audio = real-time capable).

### Stage E: Fusion (TCOpt layer, 250ms intervals)
```
For each active target with ≥8 visual + ≥2 audio embeddings:

  Temporal Attention (MPS structure, TCOpt-optimized):
    tensors = [emb_t1, emb_t2, ..., emb_t8]  shape each: (1, 128)
    bond indices between adjacent timesteps (bond_dim=32)
    → TensorNetwork(MPS, n=8, bond=32)
    → TCOpt.greedy_flops(tn) → contraction path
    → Execute via NNAPI → temporal_embedding (128-dim)

  Cross-modal Fusion (ER-like, TCOpt-optimized):
    tensors = [temporal_emb, audio_emb_1, audio_emb_2, ..., audio_emb_k]
    shared dimensions: temporal↔audio bond (dim=64), k=2-4 audio windows
    → TensorNetwork(n=3..6, edge_prob≈0.4)
    → TCOpt.greedy_size(tn) → contraction path
    → Execute via NNAPI → fused_embedding (256-dim)

  Output: MultimodalRecord{targetId, fused_embedding, timestamp, motionState}
```

TCOpt is called once per target per 250ms window — not per frame.
Path computation cost: ~1ms (from Chart 1 baseline at n=8).
Benefit: reduced peak memory per contraction (67× on MPS, 4× on ER).
On Pixel 7 Pro with 12GB RAM: this prevents memory spikes that trigger GC pauses
during sustained operation — the primary cause of dropped frames at 30+ minutes.

### Stage F: Storage
```
MultimodalRecord → Room DB (BirdEvent table, WAL mode, async insert)
ChirpEvent → Room DB (ChirpEvent table)
Detection crop → CropManager (JPEG Q=70, max 200KB, per target directory)
Timeline entry → assembled from events in last 10s, written on Mode 3 query
```

---

## 5. Thread Architecture

```
Main Thread (UI)
  └─ OverlayView invalidate @ 30fps (receives copies, never blocks on inference)

CameraThread (HIGH priority)
  └─ Camera2 callbacks → ring buffer push (non-blocking)

InferenceThread (HIGH priority, cpu_set affinity: big cores)
  └─ Frame dequeue → Detection → Tracking → every-4th Embedding extraction

AudioThread (REAL_TIME priority)
  └─ AudioRecord reads → Spectrogram → ChirpDetection → queue

FusionThread (NORMAL priority)
  └─ 250ms timer → pull embeddings → TCOpt path → NNAPI contraction → store

StorageThread (LOW priority, IO dispatcher)
  └─ Room DB inserts, JPEG writes
```

Rule: InferenceThread never waits on FusionThread. FusionThread works on copies.
Rule: Camera ring buffer uses compare-and-swap slot selection — never locks.
Rule: All UI updates via Handler.post() from worker threads.

---

## 6. TCOpt Native Bridge (JNI)

```kotlin
// TCOptBridge.kt
object TCOptBridge {
    init { System.loadLibrary("tcopt") }

    // Returns serialized path as int[] (pairs flattened)
    external fun findPath(
        nTensors: Int,
        inputIndices: Array<IntArray>,   // index labels per tensor
        sizeDictKeys: IntArray,
        sizeDictVals: IntArray,
        algorithm: Int,  // 0=greedy_size, 1=greedy_flops
    ): IntArray

    external fun getLastMetrics(): FloatArray  // [totalFlops, peakMemBytes, compositeScore]
}
```

```cpp
// tcopt_bridge.cpp
// Wraps tcopt::path_greedy_ours() and tcopt::path_greedy_flops()
// Reconstructs TensorNetwork from JNI arrays, runs path finder, returns path
// No dynamic allocation in hot path — pre-allocate index buffers per fusion call
```

The C++ TCOpt core (simulator/cost, simulator/network, baselines/wrappers) compiles
as a static library via CMake. The model/policy.py GNN is NOT ported to native —
only the greedy path finders, which are the main benefit at this network size
(n=6-10, where greedy_flops consistently wins in Chart 1).

---

## 7. Memory Budget (Pixel 7 Pro, 12GB)

```
TFLite models loaded:                   ~8 MB
YOLOv8n activation buffers:             ~6 MB
MobileNetV3 activation buffers:         ~4 MB
Mel embedding activation buffers:       ~3 MB
Embedding ring buffers (8 targets×16):  ~2 MB  (8 targets × 16 × 128 × 4 bytes)
Audio ring buffers:                     ~1 MB
Camera ring buffer (3 × YUV frames):   ~18 MB  (3 × 1080p × 1.5 bytes/px)
Room DB WAL buffer:                     ~4 MB
Overhead/stack/dalvik:                 ~30 MB
─────────────────────────────────────────
Total sustained:                       ~76 MB

Target ceiling (with GC headroom):    150 MB
Never exceed OOM threshold:           512 MB
```

TCOpt peak memory benefit:
  Without TCOpt on MPS(T=8, bond=32): simulated peak = 67MB (from Chart 1 scale)
  With TCOpt greedy path:             simulated peak = 4MB
  Delta = 63MB freed during each fusion window → prevents GC pressure at 30min

---

## 8. Graceful Degradation (Thermal / Memory)

```
ThermalMonitor state machine:
  NONE/LIGHT → full pipeline (30fps, all modes, fusion at 250ms)
  MODERATE   → reduce to 20fps, fusion at 500ms, disable Mode 3 realtime
  SEVERE     → 15fps, fusion paused, tracking only, alert in HUD
  CRITICAL   → pause inference, show warning, offer to save timeline + exit

MemoryGuard watermarks:
  >80% available heap → flush crop buffer to disk, clear embedding histories
  >90% → pause fusion, log warning
  >95% → emergency stop, save state, notify user
```

---

## 9. Build & Validation Plan

Phase 1 (Week 1-2): Vision pipeline only
  - Camera + YOLOv8n TFLite → overlay boxes at 30fps
  - Validate: sustained 30fps for 10 minutes, memory stable
  - Instrument: DebugHUD showing FPS, inference latency, memory

Phase 2 (Week 2-3): Tracking + embeddings
  - Add MultiTargetTracker, embedding extraction every 4th frame
  - Validate: ID persistence across occlusion, no fragmentation
  - Instrument: track lifetime, re-ID success rate

Phase 3 (Week 3-4): Audio pipeline
  - Add AudioCapture + ChirpDetector, validate on recorded bird audio
  - Instrument: chirp detection latency, false positive rate

Phase 4 (Week 4-5): TCOpt native bridge + fusion
  - Compile TCOpt C++ static lib, JNI bridge, NNAPI executor
  - Run fusion at 250ms, measure TCOpt vs baseline memory
  - Validate: simulated metrics match Chart 1 ratios at n=8 MPS

Phase 5 (Week 5-6): Storage + timeline
  - Room DB schema, append-only inserts, timeline assembly
  - Mode 3 UI rendering behavioral timeline from DB

Phase 6 (Week 6-7): Mode 2 (language tracking)
  - CLIP text encoder (mobile, INT8) for grounding
  - Target lock logic, suppression of non-locked detections

Phase 7: 30-minute sustained stress test
  - Memory profiling with Android Memory Profiler
  - Thermal trace with Simpleperf
  - Confirm no OOM, no ANR, graceful degradation at MODERATE thermal

---

## 10. Models & Downloads

YOLOv8n (birds variant):
  - Base: https://github.com/ultralytics/ultralytics (yolov8n.pt)
  - Fine-tune on iNaturalist birds subset or use NABirds dataset
  - Export: model.export(format='tflite', int8=True, imgsz=320)
  - Target size: <5MB

MobileNetV3-Small (visual embedding):
  - torchvision.models.mobilenet_v3_small(pretrained=True)
  - Replace classifier with Linear(576, 128) + L2Norm
  - Export to TFLite INT8 with representative dataset
  - Target size: <3MB

Mel embedding model:
  - Small 3-layer CNN on mel spectrograms
  - Input: (1, 128, 64) mel frame → output: 64-dim embedding
  - Train on BirdCLEF or xeno-canto subset
  - Export to TFLite INT8, target: <2MB

CLIP text encoder (Mode 2):
  - Use MobileCLIP-S0 (Apple, 7.1MB) or SigLIP-ViT-B/16 mobile variant
  - Text encoder only: ~3MB INT8
  - Inference: on NL query trigger, not per-frame

---

## 11. Data Schema (Room DB)

```kotlin
@Entity
data class BirdEvent(
    @PrimaryKey val id: Long = 0,
    val targetId: Int,
    val timestamp: Long,               // Unix millis
    val motionState: String,           // "perching" | "short_flight" | "hovering"
    val locationX: Float,              // bbox center, normalized 0-1
    val locationY: Float,
    val locationW: Float,
    val locationH: Float,
    val visualEmbedding: ByteArray,    // 128 × 4 bytes float32, BLOB
    val audioEmbedding: ByteArray?,    // 64 × 4 bytes float32, nullable
    val chirpLinked: Boolean,
    val confidence: Float,
    val tcoptFlops: Long,              // simulated FLOPs for this fusion
    val tcoptPeakMemBytes: Long,       // simulated peak memory
    val cropPath: String?,             // relative path to JPEG crop
)

@Entity
data class ChirpEvent(
    @PrimaryKey val id: Long = 0,
    val targetId: Int?,                // null if unassociated
    val timestamp: Long,
    val durationMs: Int,
    val peakEnergyDb: Float,
    val audioEmbedding: ByteArray,
)
```

---

## 12. Debug HUD Layout

```
┌─────────────────────────────────────────┐
│  FPS: 29  │  Detect: 11ms │ Track: 1ms  │
│  Embed: 8ms  │  Fusion: 4ms (TCOpt ✓)   │
│  Memory: 78MB / 150MB  │  Thermal: LIGHT │
│  Targets: 3  │  Chirps/min: 12           │
│  TCOpt: 3.8e7 FLOPs saved │ 61MB saved   │
└─────────────────────────────────────────┘
```

TCOpt metrics shown live: simulated FLOPs saved per fusion window,
peak memory reduction, composite score. Tap to expand tensor graph view.

---

## Appendix: TCOpt Network Structures Used

Temporal attention (MPS):
  n_sites = T (embedding timesteps, 8-16)
  bond_dim = 32 (learned attention bandwidth)
  phys_dim = 128 (visual embedding dimension)
  → path_greedy_flops wins consistently (see Chart 1, MPS row)

Cross-modal fusion (Erdős-Rényi like):
  n_tensors = 3-6 (1 temporal + k audio windows)
  edge_prob ≈ 0.4 (temporal-audio shared dimensions)
  → path_greedy_size wins (fewer shared indices, size metric more informative)
  → same structure as ErdosRenyi(n=8, p=0.4) in Chart 1

Embedding aggregation (future hook for behavior clustering):
  n_tensors = 8-12 (multi-target fusion)
  → candidate for GNNPolicy once trained (larger n = more policy benefit)
```
