package com.it.imagetrain


import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.graphics.Rect
import android.os.Bundle
import android.util.Log
import android.widget.Button
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContentProviderCompat.requireContext
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.Face
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetectorOptions
import com.google.mlkit.vision.face.FaceLandmark
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL
import kotlin.math.max
import kotlin.math.min
import kotlin.random.Random

class MainActivity : AppCompatActivity() {

    private lateinit var btnRegister: Button
    private lateinit var btnUpload: Button
    private var registeredCount: Int = 0
    private lateinit var workerCount: TextView
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        btnRegister = findViewById(R.id.btnRegister)
        btnUpload = findViewById(R.id.btnUpload)

        workerCount=findViewById(R.id.text_view_workerCount)

        btnRegister.setOnClickListener {
//            registerAllWorkers(this)
            registerAllWorkerFaces(this)
        }

        btnUpload.setOnClickListener {
            uploadFaceDb(this)
        }
    }



    fun registerAllWorkerFaces(context: Context) {
        CoroutineScope(Dispatchers.IO).launch {
            try {
                val filesDir = context.filesDir
                val dbFile = File(filesDir, "facedb.json")

                val faceRecognizer = FaceRecognizer(context)
                val faceDatabase = FaceDatabase(dbFile, faceRecognizer)

                val detectorOptions = FaceDetectorOptions.Builder()
                    .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
                    .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_ALL)
                    .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_ALL)
                    .setContourMode(FaceDetectorOptions.CONTOUR_MODE_ALL)
                    .enableTracking()
                    .build()

                val detector = FaceDetection.getClient(detectorOptions)

                val imageFiles = filesDir.listFiles { file ->
                    file.extension.lowercase() in listOf("jpg", "jpeg", "png")
                } ?: emptyArray()

                if (imageFiles.isEmpty()) {
                    Log.e("FaceRegistration", "No worker images found in ${filesDir.path}")
                    return@launch
                }

                for (file in imageFiles) {
                    val workerId = file.nameWithoutExtension // e.g. "1234"
                    val bitmap = BitmapFactory.decodeFile(file.absolutePath) ?: continue
                    val image = InputImage.fromBitmap(bitmap, 0)

                    detector.process(image)
                        .addOnSuccessListener { faces ->
                            if (faces.isEmpty()) {
                                Log.w("FaceRegistration", "No face detected in ${file.name}")
                                return@addOnSuccessListener
                            }

                            for (face: Face in faces) {
                                // Crop detected face
                                val box = face.boundingBox
//                                val cropped = Bitmap.createBitmap(
//                                    bitmap,
//                                    box.left.coerceAtLeast(0),
//                                    box.top.coerceAtLeast(0),
//                                    box.width().coerceAtMost(bitmap.width - box.left),
//                                    box.height().coerceAtMost(bitmap.height - box.top)
//                                )

                                val cropped = getCroppedFace(bitmap, face, 0);

                                val embedding = faceRecognizer.getEmbedding(cropped)
                                if (embedding == null) {
                                    Log.e("FaceRegistration", "Embedding failed for worker $workerId")
                                    continue
                                }

                                faceDatabase.addFace(workerId, embedding)
                                Log.d("FaceRegistration", "Registered face for worker $workerId")
                                 registeredCount ++
                                workerCount.text = registeredCount.toString()
                            }
                            faceDatabase.save()
//                            Toast.makeText(this, "Face data saved successfully", Toast.LENGTH_SHORT).show()

//                            Toast.makeText(context, "Worker face data saved successfully ", Toast.LENGTH_SHORT).show()

                            Log.i("FaceRegistration", "Updated face database saved to ${dbFile.path}")
                        }
                        .addOnFailureListener { e ->
                            Log.e("FaceRegistration", "Face detection failed for ${file.name}: ${e.message}")
                        }
                }
                Toast.makeText(context, "Worker face data saved successfully ", Toast.LENGTH_SHORT).show()
            } catch (e: Exception) {
                Log.e("FaceRegistration", "Error: ${e.message}", e)
            }
        }
    }
    fun getCroppedFace(frameBitmap: Bitmap, face: Face, rotationDegrees: Int): Bitmap {
        // 1️Rotate the frame if needed
        val matrix = Matrix()
        matrix.postRotate(rotationDegrees.toFloat())
        val rotatedBitmap = Bitmap.createBitmap(
            frameBitmap,
            0,
            0,
            frameBitmap.width,
            frameBitmap.height,
            matrix,
            true
        )

        // 2 Use landmarks for intelligent cropping
        val leftEye = face.getLandmark(FaceLandmark.LEFT_EYE)?.position
        val rightEye = face.getLandmark(FaceLandmark.RIGHT_EYE)?.position
        val nose = face.getLandmark(FaceLandmark.NOSE_BASE)?.position
        val mouthBottom = face.getLandmark(FaceLandmark.MOUTH_BOTTOM)?.position
        val leftEar = face.getLandmark(FaceLandmark.LEFT_EAR)?.position
        val rightEar = face.getLandmark(FaceLandmark.RIGHT_EAR)?.position

        val boundingBox = face.boundingBox

        // Calculate face dimensions for proportional cropping
        val faceHeight = boundingBox.height()
        val faceWidth = boundingBox.width()

        // 3️ Smart cropping logic
        val cropTop = if (leftEye != null && rightEye != null) {
            // Start from above eyes but include forehead (just exclude excessive forehead)
            // Use 20-30% of face height above eyes instead of fixed pixels
            val eyeLevel = min(leftEye.y, rightEye.y)
            (eyeLevel - (faceHeight * 0.15)).toInt().coerceAtLeast(0)
        } else {
            boundingBox.top
        }

        val cropBottom = if (mouthBottom != null) {
            // Include some space below chin
            (mouthBottom.y + (faceHeight * 0.2)).toInt().coerceAtMost(rotatedBitmap.height)
        } else {
            boundingBox.bottom
        }

        val cropLeft = if (leftEar != null || leftEye != null) {
            // Use ear position if available, otherwise use eye position with more space
            val leftBoundary = leftEar?.x ?: (leftEye?.x ?: boundingBox.left.toFloat())
            (leftBoundary - (faceWidth * 0.1)).toInt().coerceAtLeast(0)
        } else {
            boundingBox.left
        }

        val cropRight = if (rightEar != null || rightEye != null) {
            // Use ear position if available, otherwise use eye position with more space
            val rightBoundary = rightEar?.x ?: (rightEye?.x ?: boundingBox.right.toFloat())
            (rightBoundary + (faceWidth * 0.1)).toInt().coerceAtMost(rotatedBitmap.width)
        } else {
            boundingBox.right
        }

        val width = cropRight - cropLeft
        val height = cropBottom - cropTop

        // 4️ Ensure minimum dimensions and aspect ratio
        val minDimension = min(width, height)
        if (minDimension < 50) { // Minimum face size for embedding
            // Fallback to bounding box with padding
            return getBoundingBoxFallback(rotatedBitmap, boundingBox)
        }

        // 5️ Crop the bitmap
        return Bitmap.createBitmap(rotatedBitmap, cropLeft, cropTop, width, height)
    }

    private fun getBoundingBoxFallback(bitmap: Bitmap, boundingBox: Rect): Bitmap {
        // Add proportional padding around bounding box
        val paddingHorizontal = (boundingBox.width() * 0.2).toInt()
        val paddingVertical = (boundingBox.height() * 0.15).toInt()

        val cropLeft = (boundingBox.left - paddingHorizontal).coerceAtLeast(0)
        val cropTop = (boundingBox.top - paddingVertical).coerceAtLeast(0)
        val cropRight = (boundingBox.right + paddingHorizontal).coerceAtMost(bitmap.width)
        val cropBottom = (boundingBox.bottom + paddingVertical).coerceAtMost(bitmap.height)

        val width = cropRight - cropLeft
        val height = cropBottom - cropTop

        return Bitmap.createBitmap(bitmap, cropLeft, cropTop, width, height)
    }


//    fun getCroppedFace(frameBitmap: Bitmap, face: Face, rotationDegrees: Int): Bitmap {
//        // Rotate frame first if needed
//        val matrix = Matrix()
//        matrix.postRotate(rotationDegrees.toFloat())
//        val rotatedBitmap = Bitmap.createBitmap(
//            frameBitmap,
//            0,
//            0,
//            frameBitmap.getWidth(),
//            frameBitmap.getHeight(),
//            matrix,
//            true
//        )
//
//        // Get bounding box after rotation
//        val box = face.getBoundingBox()
//
//        // Ensure box stays inside image
//        var x = max(box.left, 0)
//        var y = max(box.top, 0)
//        var width = min(box.width(), rotatedBitmap.getWidth() - x)
//        var height = min(box.height(), rotatedBitmap.getHeight() - y)
//
//        // Add padding for full face
//        val padding = 30
//        x = max(x - padding, 0)
//        y = max(y - padding, 0)
//        width = min(width + padding * 2, rotatedBitmap.getWidth() - x)
//        height = min(height + padding * 2, rotatedBitmap.getHeight() - y)
//
//        return Bitmap.createBitmap(rotatedBitmap, x, y, width, height)
//    }
    /** Scans all worker images and generates embeddings (fake embeddings for demo). */
    private fun registerAllWorkers(context: Context) {
        CoroutineScope(Dispatchers.IO).launch {
            val filesDir = context.filesDir
            val imageFiles = filesDir.listFiles { f ->
                f.extension.lowercase() in listOf("jpg", "jpeg", "png")
            } ?: return@launch

            val facedb = JSONObject()

            for (file in imageFiles) {
                val workerId = file.nameWithoutExtension
                val bitmap = BitmapFactory.decodeFile(file.absolutePath)
                if (bitmap == null) {
                    Log.e("FaceRegistration", "Failed to load ${file.name}")
                    continue
                }

                val faces = detectFaces(bitmap)
                if (faces.isEmpty()) {
                    Log.e("FaceRegistration", "No faces detected in ${file.name}")
                    continue
                }

                // Simulated "embedding" vector
                val embedding = generateFakeEmbedding()

                facedb.put(workerId, embedding)
                Log.d("FaceRegistration", "Added embedding for worker $workerId")
            }

            // Save JSON file
            val dbFile = File(context.filesDir, "facedb.json")
            FileOutputStream(dbFile).use {
                it.write(facedb.toString(2).toByteArray())
            }

            runOnUiThread {
                Toast.makeText(context, "Saved facedb.json", Toast.LENGTH_LONG).show()
            }
        }
    }

    /** Uses ML Kit to detect faces (no custom Helper needed). */
    private suspend fun detectFaces(bitmap: Bitmap): List<Face> {
        val options = FaceDetectorOptions.Builder()
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
            .enableTracking()
            .build()

        val detector = FaceDetection.getClient(options)
        val image = InputImage.fromBitmap(bitmap, 0)

        return kotlinx.coroutines.suspendCancellableCoroutine { cont ->
            detector.process(image)
                .addOnSuccessListener { faces -> cont.resume(faces, null) }
                .addOnFailureListener { e ->
                    Log.e("MLKit", "Face detection failed: ${e.message}")
                    cont.resume(emptyList(), null)
                }
        }
    }

    /** Generates random embedding data to simulate face encoding. */
    private fun generateFakeEmbedding(): List<Float> {
        return List(128) { Random.nextFloat() } // typical embedding size = 128 floats
    }

    /** Uploads facedb.json to the given server. */
    private fun uploadFaceDb(context: Context) {
        CoroutineScope(Dispatchers.IO).launch {
            val dbFile = File(context.filesDir, "facedb.json")
            if (!dbFile.exists()) {
                runOnUiThread {
                    Toast.makeText(context, "No facedb.json found", Toast.LENGTH_SHORT).show()
                }
                return@launch
            }

            try {
                val url = URL("")
                val connection = url.openConnection() as HttpURLConnection
                connection.requestMethod = "POST"
                connection.doOutput = true
                connection.setRequestProperty("Content-Type", "application/json")

                dbFile.inputStream().use { input ->
                    connection.outputStream.use { output ->
                        input.copyTo(output)
                    }
                }

                val code = connection.responseCode
                Log.d("Upload", "Response code: $code")

                runOnUiThread {
                    Toast.makeText(context, "Upload complete ($code)", Toast.LENGTH_LONG).show()
                }
                connection.disconnect()
            } catch (e: Exception) {
                Log.e("Upload", "Upload failed: ${e.message}", e)
                runOnUiThread {
                    Toast.makeText(context, "Upload failed: ${e.message}", Toast.LENGTH_LONG).show()
                }
            }
        }
    }
}