"""
Server TTS Lokal (LFM2-Audio) — OpenAI-Compatible
Port: 8002
Endpoint: POST /v1/audio/speech

Kompatibel dengan OpenAI Python SDK (client.audio.speech.create)
sehingga bisa langsung dipakai oleh yt-short-clipper sebagai Hook TTS provider.
"""

from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel
from typing import Optional
import tempfile
import os
import time
import torch
import torchaudio
from pathlib import Path

# ── HACK: bypass HuggingFace, baca model dari lokal ───────────────────────
import liquid_audio.processor
import liquid_audio.model

LOCAL_DIR = Path("./lfm2-model-local")
liquid_audio.processor.get_model_dir = lambda *args, **kwargs: LOCAL_DIR
liquid_audio.model.get_model_dir = lambda *args, **kwargs: LOCAL_DIR
# ──────────────────────────────────────────────────────────────────────────

from liquid_audio import LFM2AudioModel, LFM2AudioProcessor, ChatState

app = FastAPI()

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Memulai server LFM2... Perangkat: {device.upper()}")
print("Memuat model LFM2-Audio dari SSD lokal...")

try:
    processor = LFM2AudioProcessor.from_pretrained("bebas").eval()
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = LFM2AudioModel.from_pretrained("bebas").eval().to(device=device, dtype=dtype)
    print("Model LFM2-Audio berhasil dimuat!")
except Exception as e:
    print(f"Gagal memuat model: {e}")


# ── GET /v1/models — diperlukan oleh OpenAI SDK saat inisialisasi ─────────

@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [
            {
                "id": "tts-1",
                "object": "model",
                "created": int(time.time()),
                "owned_by": "local",
            }
        ],
    }


# ── Mapping voice OpenAI → instruksi sistem LFM2 ──────────────────────────
# yt-short-clipper default: voice="nova"
VOICE_MAP = {
    "alloy":   "Perform TTS. Use a neutral English voice.",
    "echo":    "Perform TTS. Use a male English voice.",
    "fable":   "Perform TTS. Use a warm British male voice.",
    "onyx":    "Perform TTS. Use a deep male voice.",
    "nova":    "Perform TTS. Use a UK male voice.",       # default yt-short-clipper
    "shimmer": "Perform TTS. Use a clear female voice.",
}


# ── Request model mengikuti format OpenAI ─────────────────────────────────

class TTSRequest(BaseModel):
    model: str = "tts-1"
    input: str                          # teks yang akan diucapkan
    voice: Optional[str] = "nova"
    response_format: Optional[str] = "mp3"
    speed: Optional[float] = 1.0


# ── Endpoint utama: POST /v1/audio/speech ─────────────────────────────────
# yt-short-clipper memanggil: client.audio.speech.create(
#     model="tts-1", voice="nova", input=hook_text)

@app.post("/v1/audio/speech")
async def text_to_speech(request: TTSRequest):
    tmp_wav = None
    try:
        # 1. Tentukan instruksi suara
        system_instruction = VOICE_MAP.get(request.voice, VOICE_MAP["nova"])

        # 2. Setup chat dan generate audio
        chat = ChatState(processor)
        chat.add_system_message(system_instruction)
        chat.add_user_message(text=request.input)

        inputs = chat.get_inputs().to(device)

        audio_tokens = []
        with torch.no_grad():
            for token_tensor in model.generate_sequential(**inputs):
                audio_tokens.append(token_tensor)

        # 3. Decode menjadi waveform
        final_audio_tensor = torch.cat(audio_tokens, dim=-1)
        audio_waveform = processor.decode(final_audio_tensor)

        # 4. Simpan ke file WAV sementara
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            torchaudio.save(tmp.name, audio_waveform.cpu().float(), sample_rate=24000)
            tmp_wav = tmp.name

        # 5. Baca file dan return sebagai binary audio
        #    OpenAI SDK mengharapkan response binary (mp3/wav/opus/flac)
        #    yt-short-clipper menggunakan .stream_to_file() atau .read()
        with open(tmp_wav, "rb") as f:
            audio_bytes = f.read()

        # Tentukan media type berdasarkan response_format yang diminta
        media_type_map = {
            "mp3": "audio/mpeg",
            "wav": "audio/wav",
            "opus": "audio/ogg",
            "flac": "audio/flac",
            "aac": "audio/aac",
            "pcm": "audio/pcm",
        }
        media_type = media_type_map.get(request.response_format, "audio/wav")

        return Response(content=audio_bytes, media_type=media_type)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        if tmp_wav and os.path.exists(tmp_wav):
            os.remove(tmp_wav)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8002)
