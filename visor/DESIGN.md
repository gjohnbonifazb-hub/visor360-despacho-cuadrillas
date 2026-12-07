---
version: alpha
name: Panel de planificación y despacho · Sucursal Quevedo
description: Sistema de diseño del prototipo del TFM (Telconet, Sucursal Quevedo). Formato DESIGN.md (google-labs-code/design.md), inspirado en Material 3.
colors:
  primary: "#0b4f8c"
  on-primary: "#ffffff"
  primary-container: "#e7f0fa"
  background: "#eef1f5"
  surface: "#ffffff"
  on-surface: "#16202c"
  on-surface-variant: "#5b6877"
  outline: "#dde3ea"
  success: "#1f8a4c"
  success-container: "#e3f4ea"
  warning: "#c99a06"
  warning-container: "#fdf6d8"
  caution: "#d9730d"
  caution-container: "#fde9d6"
  error: "#c62f2f"
  error-container: "#fbe3e3"
  neutral-state: "#8795a1"
typography:
  title:
    fontFamily: Calibri, Segoe UI, Arial, sans-serif
    fontSize: 18px
    fontWeight: 600
  card-title:
    fontFamily: Calibri, Segoe UI, Arial, sans-serif
    fontSize: 15px
    fontWeight: 600
  body:
    fontFamily: Calibri, Segoe UI, Arial, sans-serif
    fontSize: 14px
  caption:
    fontFamily: Calibri, Segoe UI, Arial, sans-serif
    fontSize: 12px
  metric:
    fontFamily: Calibri, Segoe UI, Arial, sans-serif
    fontSize: 24px
    fontWeight: 700
rounded:
  sm: 6px
  md: 8px
  lg: 10px
  chip: 10px
spacing:
  xs: 4px
  sm: 8px
  md: 12px
  lg: 14px
  gutter: 18px
components:
  header:
    backgroundColor: "{colors.primary}"
    textColor: "{colors.on-primary}"
  card:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.on-surface}"
    rounded: "{rounded.lg}"
    padding: 12px
  chip-ok:
    backgroundColor: "{colors.success-container}"
    textColor: "{colors.success}"
    rounded: "{rounded.chip}"
  chip-alerta:
    backgroundColor: "{colors.error-container}"
    textColor: "{colors.error}"
    rounded: "{rounded.chip}"
  chip-neutro:
    backgroundColor: "#eceff3"
    textColor: "{colors.on-surface-variant}"
    rounded: "{rounded.chip}"
  boton-accion:
    backgroundColor: "{colors.primary}"
    textColor: "{colors.on-primary}"
    rounded: "{rounded.sm}"
---

## Overview

Herramienta operativa para coordinadores de una sucursal de soporte técnico. Prioridad absoluta: que el coordinador
entienda en segundos qué pasó, qué viene y qué hacer. Estética sobria y funcional (Material 3 como referencia), sin
adornos. Todo en español; números con coma decimal (es-EC).

Orden fijo de la información, que sigue la jornada real de la sucursal:
1. **Cierre del día** (qué se hizo hoy) → 2. **Plan de mañana** (arrastre + previstos → movilización → asignaciones)
→ 3. **Durante el día** (prioridad a lo salvable) → 4. **¿Funciona?** (prueba en sombra).

## Colors

- **Primary (#0b4f8c):** cabecera, títulos de tarjeta, acciones principales, pronóstico.
- **Success / Error:** solo para estado frente a una meta o un plazo (cumple / no cumple, salvable / vencido). Nunca
  decorativos.
- **Warning / Caution:** escala intermedia del semáforo de horas del SLA (2-3 h y 3-4 h consumidas), igual que la
  herramienta interna de la sucursal.
- **Neutral-state (#8795a1):** casos que ya no llegan a tiempo y cuadrillas ocupadas.
- Fondo gris claro y tarjetas blancas para separar bloques sin líneas pesadas.

## Typography

Calibri (coherente con la memoria del TFM). Métricas grandes (24 px, negrita) con una etiqueta corta debajo (12 px,
gris). Ningún texto de interfaz por debajo de 11 px.

## Layout

Rejilla de dos columnas en escritorio (1,15fr / 1fr), una columna por debajo de 1000 px. Banda de estado bajo la
cabecera con el dato decisivo de la pestaña (meta del SLA, demanda alta, alerta operativa). Tablas con la primera
columna alineada a la izquierda y las cifras a la derecha.

## Shapes

Tarjetas con radio de 10 px; chips con radio de 10 px; botones con radio de 6 px.

## Components

Tarjeta de métrica (valor + etiqueta), chip de estado, tabla compacta, tarjeta de cuadrilla (borde superior de color
según estado), mapa (Leaflet con fondo gris de Esri; cuadrillas agrupadas por lugar), gráficos SVG propios sin
librerías externas.

## Do's and Don'ts

- Do: la recomendación del panel debe ser SIEMPRE la regla validada en el simulador (nunca una cuenta propia distinta).
- Do: decir de dónde sale cada número (periodo, modelo, si es simulado o real) en una línea gris bajo el título.
- Do: comprobar cada versión con capturas sin errores de JavaScript en al menos dos días distintos.
- Don't: usar el número de caso de Telconet ni datos de clientes; los casos llevan un número fijo de 2026.
- Don't: depender de internet para funcionar (solo el fondo del mapa lo necesita).
- Don't: usar «refuerzo»; el término es «movilización de cuadrillas de apoyo».
