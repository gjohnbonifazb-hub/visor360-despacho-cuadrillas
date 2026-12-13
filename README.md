# Visor 360 de despacho — pronóstico de demanda y planificación de cuadrillas

Código del Trabajo Fin de Máster *Pronóstico de demanda y preposicionamiento de cuadrillas para la atención de
incidencias en Telconet Quevedo* (Máster Universitario en Análisis y Visualización de Datos Masivos, UNIR, 2026).
Autor: John Gerald Bonifaz Burgos.

El proyecto estudia por qué baja el cumplimiento del plazo de atención (SLA de 4 horas hábiles) de las incidencias
técnicas residenciales de una sucursal de telecomunicaciones, pronostica la demanda diaria por zona, evalúa con un
simulador de eventos discretos qué medidas de planificación y despacho lo recuperan, y presenta todo en un visor para
la coordinación (cierre del día → plan de mañana → despacho con revisión cada 30 minutos).

> **No contiene datos reales.** Los extractos de casos pertenecen a la empresa y no se publican, ni siquiera
> anonimizados. Para ejecutar el código se incluye un generador de **datos sintéticos** con la misma estructura. Las
> cifras que se obtienen con ellos **no** reproducen las de la memoria; el procedimiento sí.

## Estructura

```
datos_sinteticos/generar_datos_sinteticos.py    crea data/anon/*.csv con datos sintéticos
config/parametros_congelados.csv                parámetros del simulador fijados antes de la prueba en sombra
src/01_anonimizacion/anonimizar_extractos.py    solo para quien disponga de los extractos originales
src/02_capa_de_datos/capa_datos.py              universo de casos, backbone contado una vez, regla de horas hábiles
src/03_diagnostico/                             flota y carga, casos corporativos, demora de coordinación,
                                                duración en sitio, demanda por cantón
src/04_pronostico/                              pronóstico por zona (referencias, binomial negativa, TimesFM 2.5),
                                                corrección de sesgo
src/05_tiempos_de_viaje/tiempos_de_viaje.py     modelo de tiempos de viaje calibrado con rutas medidas
src/06_simulador/                               simulador, prueba en sombra, cuadrillas candidatas, calibración
visor/visor360_plantilla.html                   plantilla del visor (sin datos) y guía de diseño (DESIGN.md)
```

Cada guion escribe en `analysis/outputs/<nombre_del_guion>/` y **se detiene si esa carpeta ya existe**, para que
ningún resultado se sobrescriba.

## Nomenclatura de cuadrillas

Los datos sintéticos usan códigos genéricos `SUC <base> <tipo> <nn>`: `base` es la abreviatura de la ciudad donde se
ubica la cuadrilla (por ejemplo, QVD = Quevedo, BBY = Babahoyo), `tipo` es una sigla de tres letras que distingue el tipo de cuadrilla (el código solo diferencia entre las de soporte y las interurbanas), y `nn` es el número de la cuadrilla. Los números son **ficticios**: 71 en adelante para
las cuadrillas de los datos sintéticos y 91 en adelante para las cuadrillas candidatas del simulador; no corresponden a
ninguna cuadrilla real.

## Instalación

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
pip install timesfm torch         # opcional; sin TimesFM el pronóstico usa la binomial negativa y lo avisa
```

## Ejecución (en este orden)

```bash
python datos_sinteticos/generar_datos_sinteticos.py
python src/05_tiempos_de_viaje/tiempos_de_viaje.py
python src/03_diagnostico/flota_y_carga.py
python src/03_diagnostico/demora_coordinacion.py
python src/03_diagnostico/duracion_en_sitio.py
python src/03_diagnostico/casos_corporativos.py
python src/03_diagnostico/demanda_por_canton.py
python src/04_pronostico/pronostico_demanda.py
python src/04_pronostico/correccion_sesgo.py
python src/06_simulador/simulador_prueba_sombra.py
# Opcionales (horas de cálculo): cuadrícula de 243 combinaciones de cuadrillas y regla de despacho alternativa
python src/06_simulador/simulador_cuadrillas.py
python src/06_simulador/calibracion_despacho.py
```

## Protección de datos

La anonimización elimina nombres de clientes y empleados, textos libres y elementos de infraestructura; seudonimiza
el punto de servicio con HMAC-SHA256 (la clave se genera en local y nunca se versiona) y redondea las coordenadas a
dos decimales (~1,1 km). `.gitignore` excluye `data/`, `analysis/`, hojas de cálculo y cualquier archivo de clave.

## Licencia

MIT (ver `LICENSE`): cualquiera puede usar, copiar y modificar el código citando al autor; se ofrece sin garantía.
