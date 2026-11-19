# Señales EOG Blink-to-Speak con MLP (Proyecto Final)

**Alondra Goretti González Martínez (218534681)** y **Emiliano Barraza Cervantes (219425754)** · Profesor Emilio Barajas González

Clasificación de los 10 patrones oculares del lenguaje Blink-to-Speak (Padilla-Becerra et al., 2024) con un MLP **sin la característica `Longitud`**, antes y después de reducir por correlación (|r| > 0.8), y comparación con el árbol de decisión del artículo (CV 5 pliegues × 10: árbol con longitud 82.5 %, MLP sin longitud 54.1 %, MLP reducido 45.9 %).

## Archivos (todos en la raíz, sin carpetas)

| Archivo | Contenido |
|---|---|
| `index.html` | Página de GitHub Pages: resultados, proceso completo paso a paso (fases 1 a 5 con tablas y gráficas interactivas), laboratorio MLP en el navegador y galería de las 10 figuras |
| `dataset_eog.csv`, `dataset_reducido.csv` | Datos (30 y 18 características + `Clase`) |
| `resultados.json` | Resultados de Python que lee la página |
| `eog_mlp.py`, `generar_reporte.py`, `requirements.txt` | Código de Python |
| `fig01…fig10*.png`, demás `*.csv` | Figuras y tablas de resultados |
| `Reporte_Proyecto_Final_EOG_MLP.pdf` | Reporte |
| `guion_video.md` | Guion del video |

## Publicar en GitHub Pages

1. Sube **todos** los archivos a la raíz del repositorio (incluido `.nojekyll`).
2. **Settings → Pages → Build and deployment → Source: Deploy from a branch → Branch `main`, carpeta `/ (root)` → Save.**
3. Espera 1–2 minutos y abre `https://TU-USUARIO.github.io/NOMBRE-DEL-REPO/` (recarga con Ctrl+F5).

## Ejecutar Python en tu equipo

`eog_mlp.py` espera la estructura con carpetas del proyecto (`data/`, `figs/`, `resultados/`, `docs/`); para correrlo usa el ZIP con carpetas (`eog-blink-to-speak-mlp.zip`):

```bash
pip install -r requirements.txt
python eog_mlp.py          # unos 2 min
python generar_reporte.py  # regenera el PDF
```

## Laboratorio de la página

Entrena un MLP en JavaScript con validación cruzada de 5 pliegues y dibuja exactitud y pérdida (media ± desviación entre pliegues). Acepta cualquier CSV numérico con la columna `Clase` (1–10) al final, p. ej. `dataset_reducido.csv`. El botón *Comparar Fase 2 y Fase 4* entrena sin Longitud con todas las características y con las reducidas por correlación. Es una demostración: las cifras oficiales son las de Python y pueden diferir unos puntos.

**Video:** pega el enlace en `index.html` (busca `id="vid"`).
