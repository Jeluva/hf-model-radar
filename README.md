# hf-model-radar

CLI chica para explorar modelos del [Hugging Face Hub](https://huggingface.co) desde la terminal, sin token y sin dependencias (solo Python 3 estándar). Usa la API pública del Hub.

> Proyecto de práctica para mi portfolio. No es un producto ni está afiliado a Hugging Face.

## Qué hace

- `search`: busca modelos por texto, con filtro por tarea y orden por descargas, likes o fecha.
- `info`: ficha de un modelo (tarea, librería, licencia, descargas, parámetros, tamaño de los pesos por formato).
- `compare`: compara varios modelos lado a lado (parámetros, tamaño en safetensors, licencia, descargas).
- `vram`: estimación gruesa de memoria para inferencia en fp32, fp16, int8 e int4 (parámetros × bytes × 1.2).

Limitaciones: la estimación de memoria es aproximada (no cuenta contexto ni KV cache) y solo funciona con modelos que publican el conteo de parámetros en safetensors. Necesita conexión a internet.

## Cómo correrlo

```bash
python3 hfradar.py search sentiment --task text-classification --limit 5
python3 hfradar.py info distilbert/distilbert-base-uncased
python3 hfradar.py compare distilbert/distilbert-base-uncased google-bert/bert-base-uncased
python3 hfradar.py vram distilbert/distilbert-base-uncased
```

## Tests

Prueban las funciones puras y el comando `vram` con la red simulada:

```bash
pip install pytest && pytest -q
```
