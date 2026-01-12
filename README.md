# Face Embedding Registration (Android)

Offline face registration using **ML Kit + FaceNet (TFLite)**. Detects faces, crops using landmarks, generates **512-D embeddings**, and stores them in `facedb.json`.

## Features
- Offline ML Kit face detection
- FaceNet TFLite embeddings (512-D)
- Landmark-based aligned crop
- Flip TTA for stable embedding
- Local JSON database (`facedb.json`)

## Project Structure
- `FaceRecognizer.kt` → embedding generator
- `FaceDatabase.kt` → JSON DB manager
- `MainActivity.kt` → registration flow

## Requirements
- Android Studio + Kotlin
- ML Kit Face Detection dependency
- Copy FaceNet model to:
app/src/main/assets/facenet.tflite

csharp
Copy code

## Output
A `facedb.json` file containing:
{
"person_name": [float_512_vector]
}

markdown
Copy code

## Process
1. Detect face via ML Kit
2. Crop + align via landmarks
3. Generate 512-D embedding
4. Save to JSON DB
