"""
Server Transkripsi Lokal (Faster-Whisper) — OpenAI-Compatible
Port: 8001
Endpoint: POST /v1/audio/transcriptions

Kompatibel dengan OpenAI Python SDK (client.audio.transcriptions.create)
sehingga bisa langsung dipakai oleh yt-short-clipper sebagai Captions provider.
"""

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from typing import Optional
import tempfile
import os
import time
from faster_whisper import WhisperModel

app = FastAPI()

MODEL_SIZE = "small"

print(f"Memuat model Whisper '{MODEL_SIZE}'... (akan diunduh otomatis jika belum ada)")
model = WhisperModel(MODEL_SIZE, device="cuda", compute_type="float16")
print("Model Whisper berhasil dimuat dan siap digunakan!")


# ── GET /v1/models — diperlukan oleh OpenAI SDK saat inisialisasi ─────────

@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [
            {
                "id": "whisper-1",
                "object": "model",
                "created": int(time.time()),
                "owned_by": "local",
            }
        ],
    }


# ── Endpoint utama: POST /v1/audio/transcriptions ─────────────────────────
# Format ini persis sama dengan OpenAI Whisper API.
# yt-short-clipper memanggil: client.audio.transcriptions.create(
#     model="whisper-1", file=..., response_format="verbose_json", ...)

@app.post("/v1/audio/transcriptions")
async def transcribe_audio(
    file: UploadFile = File(...),
    model: Optional[str] = Form("whisper-1"),
    language: Optional[str] = Form(None),
    response_format: Optional[str] = Form("json"),
    temperature: Optional[float] = Form(0),
):
    tmp_path = None
    try:
        # 1. Simpan file audio ke file sementara
        suffix = os.path.splitext(file.filename or ".mp3")[1] or ".mp3"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(await file.read())
            tmp_path = tmp.name

        # 2. Transkripsi (deteksi bahasa otomatis jika language tidak diisi)
        transcribe_kwargs = {"beam_size": 5}
        if language:
            transcribe_kwargs["language"] = language

        segments, info = model_obj.transcribe(tmp_path, **transcribe_kwargs)

        # 3. Kumpulkan segmen
        segments_list = []
        words_list = []
        full_text_parts = []

        for i, seg in enumerate(segments):
            full_text_parts.append(seg.text.strip())
            segments_list.append({
                "id": i,
                "seek": 0,
                "start": round(seg.start, 2),
                "end": round(seg.end, 2),
                "text": seg.text.strip(),
                "tokens": [],
                "temperature": 0.0,
                "avg_logprob": 0.0,
                "compression_ratio": 1.0,
                "no_speech_prob": 0.0,
            })

        full_text = " ".join(full_text_parts)

        # 4. Return sesuai response_format yang diminta
        if response_format == "text":
            return full_text

        if response_format in ("verbose_json", "json"):
            response_data = {"text": full_text}
            if response_format == "verbose_json":
                response_data.update({
                    "task": "transcribe",
                    "language": info.language,
                    "duration": round(segments_list[-1]["end"] if segments_list else 0, 2),
                    "segments": segments_list,
                })
            return response_data

        # Default: json
        return {"text": full_text}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


# Alias untuk mengakses model yang sudah dimuat di atas
# (menghindari konflik nama dengan parameter `model` di endpoint)
model_obj = model


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
