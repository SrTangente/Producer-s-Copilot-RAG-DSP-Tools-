# Producer's Copilot: compositor de principio a fin

Fecha: 2026-11-20 · Estado: borrador para aprobar

## Intención y por qué

Una web donde alguien da lo que quiera (una frase, una canción de referencia, una melodía tarareada, una imagen, o nada) y, sin más intervención, recibe un tema terminado en WAV y MP3.

Es una pieza de escaparate: **sirve para demostrar que sabemos trabajar con audio**. El mérito tiene que estar en nuestro propio DSP y en que se vea el proceso, no en llamar a un modelo que lo haga todo.

## Decidido por el usuario

- Salida: un track en WAV / MP3.
- Entrada multimodal; el usuario elige qué da.
- Interacción mínima: subir/escribir y pulsar un botón.
- Objetivo: lucirse con el audio.
- Enfoque **C**: composición simbólica + síntesis, mezcla y master con DSP propio, con el motor de audio intercambiable para conectar un modelo generativo con GPU en el futuro.
- Stack **3**: FastAPI + web propia, ChromaDB ligera (embeddings sin torch) y Claude usando herramientas (sin LangChain).
- Tiene que poder alojarse gratis (Render free, como ahora).

## Objetivos

1. Generar un tema completo y coherente (intro, secciones, final) de 60 a 180 s a partir de cualquier combinación de entradas, o de ninguna.
2. Que cada sonido salga de nuestro código: síntesis, baterías, efectos, mezcla y master.
3. Que la página enseñe cómo se hizo: partitura, pistas sueltas, antes/después del master, decisiones del agente y conocimiento usado.
4. Que el master cumpla un objetivo medible (LUFS integrado y true peak por género) y la página lo demuestre con nuestro medidor BS.1770.
5. Funcionar sin clave de API (versión procedimental) y mejor con ella (Claude interpreta y compone). Como la clave la pone cada visitante, la mayoría oirá la versión procedimental: es la que más calidad tiene que tener.

## No objetivos

- Voz cantada o letras.
- Sonido indistinguible de una producción comercial; el listón es "producción electrónica cuidada", no realismo acústico.
- Editar el tema después (no es un DAW). Como mucho, "generar otra versión".
- Integrar ahora un modelo generativo de audio; solo se deja el punto de enganche.
- Cuentas de usuario o historial persistente.

## Anti-objetivos (fracaso aunque funcione)

- Que suene a notas aleatorias: sin armonía coherente, sin estructura, o con choques de tonalidad.
- Que el master clipee, bombee de forma fea o quede muy lejos del volumen objetivo.
- Copiar material de la referencia: de una canción de referencia solo se extraen rasgos (tempo, tonalidad, brillo, energía, densidad), nunca su melodía ni audio.
- Usar samples o presets de terceros: si suena, lo hemos sintetizado nosotros.
- Que la demo pública se caiga por memoria o tarde tanto que nadie espere.

## Restricciones

- Render free: 512 MB de RAM, 0,1 CPU, disco efímero, se duerme tras 15 min. La generación tiene que caber ahí: un trabajo a la vez y pistas renderizadas una a una, sumándolas a la mezcla, sin tener todas en memoria.
- 44,1 kHz. WAV 16 bit y MP3 (libsndfile 1.2 ya escribe MP3; ffmpeg está en la imagen como respaldo).
- **Decidido por el usuario: cada visitante pone su propia clave de Anthropic.** El servidor no tiene clave propia. La clave se escribe en la página, viaja con la petición por HTTPS, se usa solo para ese trabajo y nunca se guarda en el servidor ni aparece en logs ni en mensajes de error. En el navegador solo se recuerda si el usuario marca "recordar en este navegador". Sin clave, se usa el compositor procedimental. El límite por IP se mantiene para proteger la CPU, no por coste.
- El repo es público: nada de material con copyright en la base de conocimiento.

## Enfoques considerados

| | Qué es | A favor | En contra |
|---|---|---|---|
| A | Partitura + DSP propio | Gratis, encaja con "RAG + DSP Tools", luce el trabajo de audio | Suena electrónico, sin voz |
| B | Modelo generativo abierto (ACE-Step, Stable Audio Open, MusicGen) | Suena realista, puede cantar | Necesita GPU de pago; el mérito es del modelo |
| **C (elegido)** | A ahora, con motor intercambiable para B | Lo mejor de A sin cerrar B | Al principio suena a producción electrónica |

Stack: 1) Streamlit + LangChain + Chroma + sentence-transformers (original, no cabe con torch); 2) Streamlit con piezas ligeras; **3) FastAPI + web propia + Chroma ligera + agente con herramientas (elegido)**, porque es lo que mejor permite enseñar el proceso.

## Cómo funciona

```
entradas ──► 1. ingesta ──► 2. encargo (SongBrief) ──► 3. composición (Score)
                                                            │
             6. salida ◄── 5. mezcla + master ◄── 4. render de instrumentos
```

### 1. Ingesta (cada entrada aporta parte del encargo)

| Entrada | Con clave | Sin clave |
|---|---|---|
| Texto | Claude lo interpreta | Palabras clave → género, ambiente, tempo |
| Canción de referencia (audio) | Análisis DSP existente (`app/tools.py`): tempo, tonalidad, modo, brillo, energía, ancho | Igual |
| Melodía tarareada / grabada en el navegador | Seguimiento de tono (pYIN) → notas cuantizadas a la tonalidad y al tempo; se usa como motivo principal | Igual |
| Imagen | Claude la mira y propone ambiente e instrumentación | Color medio, saturación y luminosidad → modo, tempo y brillo |
| Nada | Claude elige | Elección aleatoria con semilla |

Prioridad cuando chocan: lo explícito en el texto > melodía > referencia > imagen.

### 2. Encargo (`SongBrief`)

Un objeto validado: género, tempo, tonalidad, modo, ambiente, energía (0–1), brillo (0–1), duración, instrumentación, motivo opcional (notas), semilla. La página lo enseña como "lo que entendió".

### 3. Composición (`Score`)

- **Con clave:** Claude actúa como productor con herramientas: buscar en la base de conocimiento (Chroma), leer la plantilla del género, ver el análisis de las entradas, validar una partitura. Devuelve la partitura con salida estructurada (JSON con esquema): secciones con duración en compases, progresión de acordes por sección, pistas con instrumento y notas/patrones, automatizaciones (filtro, volumen) y razones breves de sus decisiones con las fuentes citadas.
- **Sin clave (y si Claude falla):** compositor procedimental con semilla: progresiones y formas por género sacadas de plantillas, melodía por paseo restringido sobre la escala y los tonos del acorde, bajo y batería por patrones del género con variaciones.
- En ambos casos un validador comprueba tonalidad, rangos de registro, longitud y densidad antes de renderizar, y corrige lo que se salga.

### 4. Render (motor de audio intercambiable)

Interfaz `Renderer.render(score) -> stems`. Implementación actual: DSP propio, numpy/scipy con numba donde haga falta bucle por muestra (numba ya viene con librosa).

Instrumentos mínimos:
- Sintetizador sustractivo (osciladores con antialiasing PolyBLEP, filtro de estado variable con envolvente, unísono/detune) para pads, leads y bajos.
- FM de 2–4 operadores para pianos eléctricos, campanas y bajos.
- Cuerda pulsada Karplus-Strong para guitarras y plucks.
- Baterías sintetizadas: bombo (seno con barrido de tono + click), caja (tono + ruido filtrado), hi-hats (ruido / osciladores metálicos), palmas, 808.
- Texturas: ruido de vinilo y cinta para lo-fi, ruido filtrado para risers.

### 5. Mezcla y master

- Por pista: EQ (biquads), compresor, saturación, paneo, envíos.
- Buses: reverb algorítmica propia (FDN) y delay sincronizado al tempo; sidechain del bombo al bajo/pads donde lo pida el género.
- Master: EQ suave, compresión de bus, limitador con detección de true peak (sobremuestreo) y ajuste de ganancia en bucle hasta clavar el LUFS objetivo del género (±0,5 LU) con techo de true peak (−1 dBTP), medido con `LoudnessMeter` y `TruePeakMeter`.

### 6. Salida

WAV + MP3 del tema, MP3 de cada pista, la partitura en JSON, y un informe: medidas antes/después del master, curva de volumen, espectro y las decisiones del agente. Los archivos se guardan en disco temporal y caducan a la hora.

### Base de conocimiento (RAG)

- ChromaDB con el embedding por defecto (all-MiniLM-L6-v2 en ONNX, sin torch), con el modelo metido en la imagen Docker en el build para no descargarlo en marcha.
- Contenido nuevo escrito por nosotros: armonía y progresiones por género, estructura y arreglo, diseño de sonido por instrumento, mezcla por género. Se mantiene lo que ya hay de mezcla y master.
- Cada fragmento lleva metadatos (género, tema) para filtrar.

### Trabajos

Generar tarda: es un trabajo asíncrono. `POST /compose` devuelve un id; `GET /jobs/{id}` da la fase actual y el progreso; al acabar, los enlaces de los archivos. Un trabajo a la vez y una cola corta; si está llena, se avisa.

## La página

```
┌──────────────────────────────────────────────────────────────┐
│ Producer's Copilot                                           │
│ ┌──────────────────────────────────────────────┐             │
│ │ Describe el tema (opcional)…                 │             │
│ └──────────────────────────────────────────────┘             │
│ [+ Canción de referencia] [● Tararear] [+ Imagen]  Duración ▾ │
│                                  [ Generar tema ]            │
├──────────────────────────────────────────────────────────────┤
│ Entendido: synthwave · 104 BPM · La menor · nostálgico       │
│ ▶ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━  1:32   [WAV] [MP3]         │
│ Piano roll por secciones  | intro | A | B | A | outro |      │
│ Pistas: Bombo ◉S ◉M  Bajo ◉S ◉M  Pad ◉S ◉M  Lead ◉S ◉M …      │
│ Master: −14,0 LUFS · −1,0 dBTP   [antes ⇄ después]           │
│ Espectro y curva de volumen                                  │
│ Cómo se hizo: decisiones del agente + fuentes                │
│ [ Otra versión ]                                             │
└──────────────────────────────────────────────────────────────┘
```

Mientras genera, la página enseña cada fase según ocurre (entendiendo → componiendo → sintetizando pista X → mezclando → masterizando).

## Qué pasa con lo que ya existe

- Se reutilizan: `app/tools.py` (análisis y medidores), los perfiles de volumen de `app/references.py`, los documentos de mezcla, el limitador de peticiones, el Dockerfile, CI y el despliegue en Render.
- **Decisión mía:** la interfaz del analizador de mezclas desaparece de la página principal; el endpoint `/analyze` se queda porque lo usa la ingesta de referencias. El sistema de consejos (`app/tips.py`) se retira.
- La búsqueda TF-IDF se sustituye por Chroma.

## Decisiones mías (corregibles)

- Géneros de la primera versión: lo-fi hip-hop, house, synthwave, ambient, trap y drum & bass, porque son los que mejor suenan con síntesis.
- Duración por defecto 90 s, máximo 180 s.
- Grabación del tarareo en el navegador (MediaRecorder), máximo 20 s.
- Modelo de Claude: el mismo configurable de ahora (`COPILOT_MODEL`).
- Se generan 3–4 temas de demo y se guardan en el repo para el README y para que la página tenga ejemplos aunque nadie genere.
- Tiempo objetivo: un tema de 90 s en menos de 2 minutos en Render free. **Decidido por el usuario:** si no se llega, se acepta esperar hasta 5 minutos, con el progreso de cada fase a la vista. Por encima de 5 minutos, primero se baja la calidad del render (menos voces de unísono, reverb más corta) y la duración se toca solo en último caso.
- **Primer paso de la construcción:** un prototipo desechable que mida tiempo y memoria del render completo (unas pistas, reverb, limitador, MP3) dentro de un contenedor limitado a 512 MB y 0,1 CPU, antes de trabajar los instrumentos en serio. Lo que mida decide cuánta riqueza cabe.
- Las MP3 de cada pista se generan al pedirlas (primera escucha o descarga), no todas al final.
- Idioma: la página, la API y la base de conocimiento en inglés (es un escaparate y el modelo de embeddings es inglés). El usuario puede escribir en cualquier idioma: con clave, Claude traduce la consulta antes de buscar; sin clave, el intérprete de palabras clave entiende español e inglés.
- Volumen del master: todos los géneros a −14 LUFS integrados y −1 dBTP (lo que usan las plataformas de streaming; un master más alto lo bajarían igualmente), salvo ambient a −16 LUFS. Se añaden perfiles nuevos para house, synthwave, ambient y drum & bass. Clavarlo a ±0,5 LU es lo que se demuestra; un master más fuerte queda fuera por coste de CPU.
- Claude no escribe cada nota: decide forma, secciones, acordes, sonidos, motivos y automatizaciones, y el código procedimental desarrolla las notas a partir de eso. Así es más barato, más rápido y el compositor procedimental se trabaja igual de bien en ambos casos.

## Pruebas

- Por bloque DSP: el oscilador da la frecuencia correcta (FFT) sin aliasing por encima de un umbral; Karplus-Strong afinado a ±5 cents; el limitador nunca supera el techo de true peak; el master queda a ±0,5 LU del objetivo.
- Composición: toda partitura validada está en tonalidad, dentro de los rangos y con la duración pedida; misma semilla → mismo resultado.
- Ingesta: tarareo sintético conocido → notas correctas; referencia sintética → tempo y tonalidad.
- De punta a punta: con y sin Claude (cliente falso), el trabajo termina y produce WAV/MP3 válidos; prueba de memoria en el contenedor limitado a 512 MB.

## Lo que queda al constructor

Algoritmos concretos de cada instrumento y efecto, el esquema exacto de `SongBrief` y `Score`, el contenido de la base de conocimiento, el diseño visual de la página y la división en módulos.
