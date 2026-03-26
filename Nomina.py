import argparse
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


OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = "gpt-4o-mini"
OPENAI_URL = "https://api.openai.com/v1/chat/completions"


def extraer_texto_pdf(ruta_pdf: Path) -> str:
    reader = PdfReader(str(ruta_pdf))
    paginas = []

    for pagina in reader.pages:
        paginas.append(pagina.extract_text() or "")

    texto = "\n".join(paginas).strip()
    if not texto:
        raise ValueError(
            "No se pudo extraer texto del PDF. "
            "Puede ser un PDF escaneado (imagen) y necesitar OCR."
        )
    return texto


def construir_prompt(texto_documento: str) -> str:
    return f"""
Extrae TODOS los datos posibles de la siguiente nomina en PDF.

Devuelve SOLO JSON valido (sin markdown, sin comentarios) con esta estructura exacta:
{{
  "documento": {{
    "tipo": "nomina",
    "idioma": "string o null",
    "moneda": "string o null"
  }},
  "empresa": {{
    "nombre": "string o null",
    "cif": "string o null",
    "ccc": "string o null",
    "direccion": "string o null",
    "centro_trabajo": "string o null"
  }},
  "trabajador": {{
    "nombre_completo": "string o null",
    "dni_nie": "string o null",
    "naf": "string o null",
    "categoria_grupo_profesional": "string o null",
    "grupo_cotizacion": "string o null",
    "antiguedad": "string o null",
    "tipo_contrato": "string o null",
    "jornada": "string o null",
    "puesto_trabajo": "string o null"
  }},
  "periodo_liquidacion": {{
    "fecha_inicio": "string o null",
    "fecha_fin": "string o null",
    "dias_liquidacion": "number o null",
    "fecha_pago": "string o null"
  }},
  "devengos": {{
    "lineas": [
      {{
        "concepto": "string",
        "cantidad": "number o null",
        "precio_unidad": "number o null",
        "importe": "number o null",
        "tipo": "salarial o no_salarial o null"
      }}
    ],
    "total_devengado": "number o null"
  }},
  "deducciones": {{
    "lineas": [
      {{
        "concepto": "string",
        "base": "number o null",
        "porcentaje": "number o null",
        "importe": "number o null"
      }}
    ],
    "total_deducciones": "number o null"
  }},
  "bases": {{
    "base_contingencias_comunes": "number o null",
    "base_contingencias_profesionales": "number o null",
    "base_desempleo": "number o null",
    "base_irpf": "number o null",
    "base_horas_extra": "number o null"
  }},
  "totales": {{
    "liquido_a_percibir": "number o null",
    "coste_total_empresa": "number o null"
  }},
  "otros_datos": {{
    "pagas_extra_prorrateadas": "boolean o null",
    "iban": "string o null",
    "forma_pago": "string o null",
    "observaciones": "string o null"
  }},
  "campos_no_clasificados": {{
    "texto": [
      "string"
    ]
  }}
}}

Reglas:
- Si falta un dato, usa null.
- No inventes datos.
- Respeta tildes y mayusculas tal y como aparezcan.
- Convierte importes a numero decimal (sin simbolo de moneda). Si no se puede, null.
- Incluye en "campos_no_clasificados.texto" cualquier dato relevante que no encaje en los campos anteriores.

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


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extraer todos los datos posibles de una nomina en PDF usando OpenAI."
    )
    parser.add_argument("pdf", type=str, help="Ruta al archivo PDF.")
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default="salida_nomina.json",
        help="Ruta del JSON de salida.",
    )
    args = parser.parse_args()

    ruta_pdf = Path(args.pdf)
    if not ruta_pdf.exists():
        raise FileNotFoundError(f"No existe el archivo: {ruta_pdf}")
    if ruta_pdf.suffix.lower() != ".pdf":
        raise ValueError("El archivo de entrada debe ser un PDF.")

    texto = extraer_texto_pdf(ruta_pdf)
    prompt = construir_prompt(texto)
    resultado = llamar_openai(prompt, OPENAI_API_KEY)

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
