package com.it.imagetrain
import android.content.Context
import android.content.res.AssetFileDescriptor
import android.content.res.AssetManager
import android.graphics.Bitmap
import android.graphics.Matrix
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.io.IOException
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import kotlin.math.max
import kotlin.math.sqrt

class FaceRecognizer(context: Context) {

    companion object {
        private const val USE_PREWHITEN = true
        private const val USE_FLIP_TTA = true

        private const val MODEL_INPUT_SIZE = 160
        private const val CHANNELS = 3
        private const val EMBEDDING_SIZE = 512
        private const val IMAGE_MEAN = 127.5f
        private const val IMAGE_STD = 128.0f

        @Throws(IOException::class)
        fun loadModelFile(assets: AssetManager, modelPath: String): MappedByteBuffer {
            val fd: AssetFileDescriptor = assets.openFd(modelPath)
            FileInputStream(fd.fileDescriptor).use { fis ->
                val fc: FileChannel = fis.channel
                return fc.map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength)
            }
        }
    }

    private val interpreter: Interpreter = Interpreter(loadModelFile(context.assets, "facenet_512.tflite"))


    fun getEmbedding(faceCrop: Bitmap): FloatArray {
        // 1) original
        val e1 = inferSingle(faceCrop)

        if (USE_FLIP_TTA) {
            // 2) horizontally flipped
            val flipped = flipHorizontal(faceCrop)
            val e2 = inferSingle(flipped)

            // 3) average & L2-normalize again
            for (i in 0..<EMBEDDING_SIZE) e1[i] = 0.5f * (e1[i] + e2[i])
        }
        l2Normalize(e1)
        return e1
    }


    // ---------- Core inference ----------
    private fun inferSingle(bmp: Bitmap): FloatArray {
        val input = Bitmap.createScaledBitmap(bmp, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE, true)
        val buffer = if (USE_PREWHITEN)
            preprocessPrewhiten(input)
        else
            preprocessMeanStd(input)

        val out: Array<FloatArray> = Array<FloatArray>(1) { FloatArray(EMBEDDING_SIZE) }
        interpreter.run(buffer, out)
        val emb = out[0]
        l2Normalize(emb) // always normalize embeddings
        return emb
    }

    private fun preprocessMeanStd(img: Bitmap): ByteBuffer {
        val sz = MODEL_INPUT_SIZE
        val buf = ByteBuffer.allocateDirect(4 * sz * sz * CHANNELS).order(ByteOrder.nativeOrder())
        val pixels = IntArray(sz * sz)
        img.getPixels(pixels, 0, sz, 0, 0, sz, sz)
        var idx = 0
        for (i in 0..<sz * sz) {
            val p = pixels[idx++]
            buf.putFloat((((p shr 16) and 0xFF) - IMAGE_MEAN) / IMAGE_STD)
            buf.putFloat((((p shr 8) and 0xFF) - IMAGE_MEAN) / IMAGE_STD)
            buf.putFloat(((p and 0xFF) - IMAGE_MEAN) / IMAGE_STD)
        }
        buf.rewind()
        return buf
    }

    private fun preprocessPrewhiten(img: Bitmap): ByteBuffer {
        val sz = MODEL_INPUT_SIZE
        // 1) extract floats 0..255
        val rgb = FloatArray(sz * sz * CHANNELS)
        val pixels = IntArray(sz * sz)
        img.getPixels(pixels, 0, sz, 0, 0, sz, sz)
        var pi = 0
        var ri = 0
        for (i in 0..<sz * sz) {
            val p = pixels[pi++]
            rgb[ri++] = ((p shr 16) and 0xFF).toFloat()
            rgb[ri++] = ((p shr 8) and 0xFF).toFloat()
            rgb[ri++] = (p and 0xFF).toFloat()
        }

        // 2) prewhiten (per-image mean/std)
        prewhiten(rgb)

        // 3) pack into ByteBuffer
        val buf = ByteBuffer.allocateDirect(4 * sz * sz * CHANNELS).order(ByteOrder.nativeOrder())
        for (v in rgb) buf.putFloat(v)
        buf.rewind()
        return buf
    }

    private fun prewhiten(rgb: FloatArray) {
        var mean = 0.0
        var sq = 0.0
        for (v in rgb) {
            mean += v.toDouble()
            sq += (v * v).toDouble()
        }
        val n = rgb.size
        mean /= n.toDouble()
        val variance = (sq / n) - mean * mean
        val std = max(sqrt(max(variance, 1e-6)), 1.0 / sqrt(n.toDouble()))
        for (i in 0..<n) rgb[i] = ((rgb[i] - mean) / std).toFloat()
    }

    private fun l2Normalize(v: FloatArray) {
        var s = 0.0
        for (x in v) s += (x * x).toDouble()
        val norm = sqrt(max(s, 1e-12)).toFloat()
        for (i in v.indices) v[i] /= norm
    }

    private fun flipHorizontal(src: Bitmap): Bitmap {
        val m = Matrix()
        m.preScale(-1f, 1f)
        return Bitmap.createBitmap(src, 0, 0, src.getWidth(), src.getHeight(), m, false)
    }

//    fun getEmbedding(faceCrop: Bitmap): FloatArray {
//        val e1 = inferSingle(faceCrop)
//
//        if (USE_FLIP_TTA) {
//            val flipped = flipHorizontal(faceCrop)
//            val e2 = inferSingle(flipped)
//
////            for (i in e1.indices) {
////                e1[i] = 0.5f * (e1[i] + e2[i])
////            }
//
//            // 3) average & L2-normalize again
//            for (i in 0..<EMBEDDING_SIZE) e1[i] = 0.5f * (e1[i] + e2[i])
//        }
//
//        l2Normalize(e1)
//        return e1
//    }
//
//    /** Single forward pass of model */
//    private fun inferSingle(bitmap: Bitmap): FloatArray {
//        val resized = Bitmap.createScaledBitmap(bitmap, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE, true)
//        val input = bitmapToFloatArray(resized)
//        val output = Array(1) { FloatArray(EMBEDDING_SIZE) }
//
//        interpreter.run(input, output)
//        return output[0]
//    }
//
//    private fun bitmapToFloatArray(bitmap: Bitmap): Array<Array<Array<FloatArray>>> {
//        val input = Array(1) { Array(MODEL_INPUT_SIZE) { Array(MODEL_INPUT_SIZE) { FloatArray(CHANNELS) } } }
//
//        for (y in 0 until MODEL_INPUT_SIZE) {
//            for (x in 0 until MODEL_INPUT_SIZE) {
//                val pixel = bitmap.getPixel(x, y)
//                val r = (pixel shr 16 and 0xFF).toFloat()
//                val g = (pixel shr 8 and 0xFF).toFloat()
//                val b = (pixel and 0xFF).toFloat()
//
//                if (USE_PREWHITEN) {
//                    val mean = (r + g + b) / 3f
//                    val std = sqrt(((r - mean) * (r - mean) + (g - mean) * (g - mean) + (b - mean) * (b - mean)) / 3f)
//                    input[0][y][x][0] = (r - mean) / (std + 1e-6f)
//                    input[0][y][x][1] = (g - mean) / (std + 1e-6f)
//                    input[0][y][x][2] = (b - mean) / (std + 1e-6f)
//                } else {
//                    input[0][y][x][0] = (r - IMAGE_MEAN) / IMAGE_STD
//                    input[0][y][x][1] = (g - IMAGE_MEAN) / IMAGE_STD
//                    input[0][y][x][2] = (b - IMAGE_MEAN) / IMAGE_STD
//                }
//            }
//        }
//        return input
//    }
//
//    private fun flipHorizontal(src: Bitmap): Bitmap {
//        val matrix = Matrix()
//        matrix.preScale(-1f, 1f)
//        return Bitmap.createBitmap(src, 0, 0, src.width, src.height, matrix, true)
//    }
//
//    private fun l2Normalize(embedding: FloatArray) {
//        var sum = 0f
//        for (v in embedding) sum += v * v
//        val norm = sqrt(sum)
//        if (norm > 0) {
//            for (i in embedding.indices) embedding[i] /= norm
//        }
//    }
}