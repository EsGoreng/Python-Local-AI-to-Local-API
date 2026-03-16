from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from typing import Optional, List
import torch
import time
import uuid

app = FastAPI()

model_path = "./gemma-model-local"
print("Memuat model dari folder lokal...")

tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)

model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.float16,
    device_map="auto",
    low_cpu_mem_usage=True,
    trust_remote_code=True,
    local_files_only=True
)

pipe = pipeline("text-generation", model=model, tokenizer=tokenizer)
print("Model Gemma berhasil dimuat dan siap digunakan!")


# ── Models ──────────────────────────────────────────────────────────────────

class Message(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    model: str = "gemma-local"
    messages: List[Message]
    max_tokens: Optional[int] = 512
    temperature: Optional[float] = 0.7
    top_p: Optional[float] = 0.9


# ── GET /v1/models — diperlukan OpenAI SDK saat ping pertama ────────────────

@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [
            {
                "id": "gemma-local",
                "object": "model",
                "created": int(time.time()),
                "owned_by": "local",
            }
        ],
    }


# ── POST /v1/chat/completions — endpoint utama ──────────────────────────────

@app.post("/v1/chat/completions")
async def chat_completions(request: ChatRequest):
    try:
        messages_dict = [{"role": m.role, "content": m.content} for m in request.messages]
        full_prompt = tokenizer.apply_chat_template(
            messages_dict, tokenize=False, add_generation_prompt=True
        )

        outputs = pipe(
            full_prompt,
            max_new_tokens=request.max_tokens,
            do_sample=True,
            temperature=request.temperature,
            top_p=request.top_p,
        )

        response_text = outputs[0]["generated_text"][len(full_prompt):].strip()

        prompt_tokens = len(tokenizer.encode(full_prompt))
        completion_tokens = len(tokenizer.encode(response_text))

        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": request.model,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": response_text,
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
