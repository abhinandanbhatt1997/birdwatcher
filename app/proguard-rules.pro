# proguard-rules.pro — AvianScope release build

# ── Keep JNI bridge ───────────────────────────────────────────────────────────
# The TCOptBridge class has `external fun` declarations matched by C++ JNI symbols.
# If ProGuard renames or removes the class, the JNI symbol lookup fails at runtime.
-keep class com.avianscope.fusion.TCOptBridge { *; }
-keep class com.avianscope.fusion.TCOptAlgorithm { *; }
-keep class com.avianscope.fusion.ContractionResult { *; }
-keep class com.avianscope.fusion.TensorDescriptor { *; }

# ── Keep Room entities and DAOs ───────────────────────────────────────────────
-keep class com.avianscope.storage.** { *; }
-keep @androidx.room.Entity class * { *; }
-keep @androidx.room.Dao interface * { *; }
-keep @androidx.room.Database class * { *; }
-keep @androidx.room.TypeConverters class * { *; }

# ── TensorFlow Lite ───────────────────────────────────────────────────────────
-keep class org.tensorflow.lite.** { *; }
-keep class org.tensorflow.lite.gpu.** { *; }
-dontwarn org.tensorflow.lite.**

# ── Keep native method signatures ─────────────────────────────────────────────
-keepclasseswithmembernames class * {
    native <methods>;
}

# ── Kotlin coroutines ─────────────────────────────────────────────────────────
-keepclassmembernames class kotlinx.** {
    volatile <fields>;
}
-dontwarn kotlinx.coroutines.**

# ── General Android ───────────────────────────────────────────────────────────
-keepattributes *Annotation*
-keepattributes SourceFile,LineNumberTable
-keep public class * extends android.view.View
