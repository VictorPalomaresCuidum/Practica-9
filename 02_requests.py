


import urllib.request
import json
import os

import requests

OPENAI_KEY = os.getenv("OPENAI_API_KEY")

def call_openai_gpt(api_key, prompt):
  if not api_key:
    raise ValueError("Falta la variable de entorno OPENAI_API_KEY")

  url = "https://api.openai.com/v1/chat/completions"
  headers = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {api_key}"
  }
  data = {
    "model": "gpt-4o-mini",
    "messages": [{"role": "user", "content": prompt}]
  }

  response = requests.post(url, json=data, headers=headers, timeout=30)
  response.raise_for_status()
  return response.json()

try:
  api_response = call_openai_gpt(
    OPENAI_KEY,
    "Escribe un breve poema sobre la programación"
  )
  print(api_response["choices"][0]["message"]["content"])
except ValueError as e:
  print(f"Error de configuración: {e}")
except requests.exceptions.RequestException as e:
  print(f"Error en la solicitud: {e}")
except (KeyError, IndexError) as e:
  print(f"Respuesta inesperada de la API: {e}")
