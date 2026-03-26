import argparse
import base64
import io
import json
import os
from pathlib import Path

import requests

try:
    from pypdf import PdfReader
except ImportError as exc:
    raise ImportError(
        "Falta la libreria 'pypdf'. Instalala con: pip install pypdf"
    ) from exc
try:
    import pypdfium2 as pdfium
except ImportError as exc:
    raise ImportError(
        "Falta la libreria 'pypdfium2'. Instalala con: pip install pypdfium2"
    ) from exc


OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = "gpt-4o-mini"
OPENAI_URL = "https://api.openai.com/v1/chat/completions"


def extraer_texto_pdf(ruta_pdf: Path) -> str:
    reader = PdfReader(str(ruta_pdf))
    paginas = []

    for pagina in reader.pages:
        paginas.append(pagina.extract_text() or "")

    return "\n".join(paginas).strip()


def convertir_pdf_a_imagenes_base64(ruta_pdf: Path, escala: float = 2.0) -> list[str]:
    pdf = pdfium.PdfDocument(str(ruta_pdf))
    imagenes_base64: list[str] = []

    for i in range(len(pdf)):
        pagina = pdf[i]
        bitmap = pagina.render(scale=escala)
        imagen = bitmap.to_pil()
        buffer = io.BytesIO()
        imagen.save(buffer, format="PNG")
        imagenes_base64.append(base64.b64encode(buffer.getvalue()).decode("utf-8"))

    if not imagenes_base64:
        raise ValueError("No se pudieron convertir paginas del PDF a imagen.")
    return imagenes_base64


def construir_prompt(texto_documento: str) -> str:
    return f"""
Extrae del siguiente documento de alta/contrato de la Seguridad Social los datos pedidos.

Devuelve SOLO JSON valido (sin markdown, sin comentarios) con esta estructura exacta:
{{
  "trabajador": {{
    "dni": "string o null",
    "nombre": "string o null",
    "primer_apellido": "string o null",
    "segundo_apellido": "string o null",
    "email": "string o null",
    "movil": "string o null"
  }},
  "empleador": {{
    "dni": "string o null",
    "nombre": "string o null",
    "primer_apellido": "string o null",
    "segundo_apellido": "string o null",
    "email": "string o null",
    "movil": "string o null"
  }}
}}

Reglas:
- Si falta un dato, usa null.
- No inventes datos.
- Respeta tildes y mayusculas tal y como aparezcan.
- Darme solo lo que te pido 

DOCUMENTO:
\"\"\"
{texto_documento}
\"\"\"
""".strip()


def llamar_openai(prompt: str, api_key: str) -> dict:
    if not api_key:
        raise ValueError("Falta la variable de entorno OPENAI_API_KEY.")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": OPENAI_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "response_format": {"type": "json_object"},
        "temperature": 0,
    }

    response = requests.post(OPENAI_URL, headers=headers, json=payload, timeout=90)
    response.raise_for_status()
    data = response.json()
    content = data["choices"][0]["message"]["content"]
    return json.loads(content)


def llamar_openai_con_imagenes(prompt: str, imagenes_base64: list[str], api_key: str) -> dict:
    if not api_key:
        raise ValueError("Falta la variable de entorno OPENAI_API_KEY.")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    contenido_usuario = [{"type": "text", "text": prompt}]
    for imagen_b64 in imagenes_base64:
        contenido_usuario.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{imagen_b64}"},
            }
        )

    payload = {
        "model": OPENAI_MODEL,
        "messages": [{"role": "user", "content": contenido_usuario}],
        "response_format": {"type": "json_object"},
        "temperature": 0,
    }

    response = requests.post(OPENAI_URL, headers=headers, json=payload, timeout=120)
    response.raise_for_status()
    data = response.json()
    content = data["choices"][0]["message"]["content"]
    return json.loads(content)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extraer datos de trabajador y empleador desde un PDF usando OpenAI."
    )
    parser.add_argument("pdf", type=str, help="Ruta al archivo PDF.")
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default="salida_contrato.json",
        help="Ruta del JSON de salida.",
    )
    args = parser.parse_args()

    ruta_pdf = Path(args.pdf)
    if not ruta_pdf.exists():
        raise FileNotFoundError(f"No existe el archivo: {ruta_pdf}")
    if ruta_pdf.suffix.lower() != ".pdf":
        raise ValueError("El archivo de entrada debe ser un PDF.")

    texto = extraer_texto_pdf(ruta_pdf)

    if texto:
        prompt = construir_prompt(texto)
        resultado = llamar_openai(prompt, OPENAI_API_KEY)
    else:
        prompt_ocr = (
            "El PDF es escaneado. Extrae los mismos datos solicitados y devuelve SOLO JSON valido "
            "con la misma estructura indicada. No inventes datos, usa null cuando falte informacion."
        )
        imagenes = convertir_pdf_a_imagenes_base64(ruta_pdf)
        resultado = llamar_openai_con_imagenes(prompt_ocr, imagenes, OPENAI_API_KEY)

    salida = Path(args.output)
    salida.write_text(json.dumps(resultado, ensure_ascii=False, indent=2), encoding="utf-8")

    print("JSON generado correctamente:")
    print(json.dumps(resultado, ensure_ascii=False, indent=2))
    print(f"\nGuardado en: {salida.resolve()}")


if __name__ == "__main__":
    try:
        main()
    except requests.exceptions.RequestException as e:
        print(f"Error en la solicitud a OpenAI: {e}")
    except json.JSONDecodeError:
        print("La respuesta del modelo no fue JSON valido.")
    except Exception as e:
        print(f"Error: {e}")
