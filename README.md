# Portfolio Optimizer · Ejercicio técnico de Inversiones

API REST en Python/FastAPI para encontrar un portafolio long-only, totalmente invertido, con un máximo de volatilidad anual y un techo de peso por activo. La demo usa datos ficticios, no convierte estimaciones históricas en una recomendación de inversión y no guarda las cargas.

## Método

Uso Markowitz con objetivo explícito: maximizar el retorno aritmético anualizado estimado, sujeto a `sum(w) = 1`, `0 <= w[i] <= max_weight` y `wᵀΣw <= risk_level²`. Estimo la media y la covarianza muestral a partir de retornos diarios sincronizados y anualizo con 252 sesiones. Para moderar correlaciones ruidosas, mezclo un 5% de la diagonal con el 95% de la covarianza anualizada. El parámetro es fijo y se documenta para que el resultado sea reproducible; no afirma mejorar el rendimiento futuro.

Primero compruebo si el límite por activo permite invertir el 100%. Luego calculo el portafolio de mínima varianza para distinguir un límite de riesgo imposible de un fallo numérico. Si el máximo retorno sin restricción de volatilidad ya cumple todos los límites, es óptimo también con ellos. En otro caso uso SLSQP con gradientes analíticos. Siempre vuelvo a verificar las restricciones antes de devolver pesos; no relajo el límite en silencio. Si todo el universo tiene igual retorno estimado, el desempate favorece la menor volatilidad. La tolerancia numérica se define en el dominio y se prueba aparte.

La volatilidad es más fácil de explicar y verificar que una métrica de colas para este MVP. El costo: la media histórica es ruidosa y la covarianza puede cambiar; la anualización supone una dinámica suficientemente estable para servir como aproximación, y no captura bien colas, costos, liquidez ni riesgo cambiario. En producción validaría estabilidad fuera de muestra, trazabilidad de los datos y sensibilidad a los supuestos antes de usarlo en decisiones.

## Levantar y probar

```sh
python -m venv .venv
. .venv/bin/activate
pip install -r requirements-dev.txt
OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -v
OPENBLAS_NUM_THREADS=1 uvicorn app:app --host 127.0.0.1 --port 8000
```

Usa Python 3.12. Abre `http://127.0.0.1:8000` para el formulario o `/docs` para el contrato y probar el endpoint.

```sh
curl --fail-with-body http://127.0.0.1:8000/optimize-portfolio \
  -F 'file=@public/sample.csv;type=text/csv' \
  -F 'risk_level=0.18' \
  -F 'max_weight=0.40'
```

El objeto JSON contiene solo `optimal_portfolio` y un peso decimal por ticker. `risk_level=0.18` significa 18% de volatilidad anual; `max_weight=0.40`, como máximo 40% del portafolio en un activo. No fijes manualmente el encabezado multipart al usar `curl -F`: curl añade el boundary.

**Datos:** CSV UTF-8, una fecha ISO por fila y un ticker por columna, con retornos decimales (`0.01` = 1%). La cabecera de la primera columna puede ir vacía, como en el ejemplo del enunciado. Se usa el panel de fechas completo para estimar una sola covarianza y se excluyen filas que tengan cotizaciones ausentes; nunca se imputan como ceros. Se rechazan fechas/tickers duplicados, valores no finitos y filas con estructura inválida. Con menos de dos observaciones completas no hay estimación. Tener dos observaciones habilita el cálculo matemático, no aporta confianza estadística.

**Límites:** 100 activos, 3.000 filas, 1,4 MB de CSV. No se almacenan archivos ni se envían a ningún proveedor externo. `400` multipart inválido, `413` tamaño excedido, `415` tipo de cuerpo incorrecto, `422` entrada inválida o problema infactible, `503` no se pudo verificar una solución. Si hay inviabilidad, la API devuelve el menor límite necesario (peso o riesgo) cuando se puede determinar.

## Cómo lo operaría

Mantendría el solver separado del transporte. Empezaría con FastAPI en un contenedor sin estado, detrás de un gateway con TLS, autenticación y cuotas para clientes. Establecería límites de carga y ejecución, un hilo BLAS por worker y concurrencia baja medida con datos representativos. Para universos pequeños preservaría el POST síncrono; si la latencia o la cola de CPU salen del objetivo, añadiría un flujo asíncrono aparte, con cola acotada, idempotencia, API de estado y resultados de vida corta. No introduciría Kubernetes ni una base de datos en la versión inicial para un cálculo que no requiere estado.

Registraría ID de solicitud, versión del modelo, tamaño del panel, latencia y resultado del solver (viable, infactible, error), sin guardar CSV, posiciones ni pesos en logs. Separaría la salud HTTP de la calidad de cálculo. CI ejecutaría pruebas del contrato, casos límite, verificación de restricciones y comparaciones con un óptimo conocido; promovería la misma imagen validada mediante un canary con rollback. Para un uso real de Inversiones fijaría política de datos, permisos y trazabilidad (fuente, fecha de corte y versión del modelo) antes de operar.
