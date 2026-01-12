package com.it.imagetrain

import android.util.Log
import com.google.gson.Gson
import com.google.gson.reflect.TypeToken
import java.io.File
import java.io.FileReader
import java.io.FileWriter
import java.io.IOException

class FaceDatabase(
    private val databaseFile: File,
    private val faceRecognizer: FaceRecognizer // we'll assume you'll define this later
) {

    private val gson = Gson()
    private val registeredFaces = mutableMapOf<String, FloatArray>()

    init {
        load()
    }

    fun addFace(workerId: String, embedding: FloatArray) {
        registeredFaces[workerId] = embedding
        Log.d("FaceDatabase", "Registered face for worker $workerId")
    }

    fun load() {
        if (!databaseFile.exists()) {
            Log.w("FaceDatabase", "Database file not found. Starting fresh.")
            return
        }
        try {
            FileReader(databaseFile).use { reader ->
                val type = object : TypeToken<HashMap<String, FloatArray>>() {}.type
                val loadedFaces: HashMap<String, FloatArray>? = gson.fromJson(reader, type)
                if (loadedFaces != null) {
                    registeredFaces.clear()
                    registeredFaces.putAll(loadedFaces)
                    Log.d("FaceDatabase", "Loaded ${registeredFaces.size} faces from DB")
                }
            }
        } catch (e: IOException) {
            Log.e("FaceDatabase", "Error loading face database", e)
        }
    }

    fun save() {
        try {
            FileWriter(databaseFile).use { writer ->
                gson.toJson(registeredFaces, writer)
                Log.d("FaceDatabase", "Saved ${registeredFaces.size} faces to DB")
            }
        } catch (e: IOException) {
            Log.e("FaceDatabase", "Error saving face database", e)
        }
    }
}

data class RegisteredFace(
    val workerId: String,
    val embedding: FloatArray
)