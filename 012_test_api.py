# Simpan sebagai test_api.py dan jalankan dengan "python test_api.py"
import requests

url = "http://localhost:8000/v1/chat"
payload = {
    "prompt": "Halo Gemma, apa kabar hari ini?",
    "max_tokens": 100,
    "temperature": 0.7
}

response = requests.post(url, json=payload)
print(response.json())
