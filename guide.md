Guía de Estudio

AI Engineering y LLMs para  
Full Stack Engineers

Diciembre 2025

Versión 1.0

# Introducción

Esta guía se elaboró para brindar una ruta de aprendizaje práctica y consistente sobre AI Engineering y LLMs, enfocada en perfiles Full Stack Web (Semi-Senior/Senior). En el contexto actual, existe una alta disponibilidad de recursos y tutoriales, pero con frecuencia priorizan demostraciones ("demos") por encima de prácticas de ingeniería orientadas a producción. El objetivo de este documento es ayudar a cerrar esa brecha, proporcionando un plan que enfatiza confiabilidad, control, medición y seguridad al integrar modelos probabilísticos dentro de sistemas deterministas.

Esta no es una guía exhaustiva. Su propósito es orientativo: prioriza conceptos y prácticas de mayor retorno para acelerar la adopción interna y facilitar la construcción de soluciones robustas. Se espera que cada persona adapte el contenido a su contexto y a las necesidades del producto.

# Propósito y modalidad de uso

Se recomienda seguir el plan en orden, semana a semana. Cada semana incluye: (1) un objetivo, (2) los temas a aprender, y (3) un proyecto para práctica y validación mediante entregables en GitHub. La guía está diseñada para favorecer el aprendizaje aplicado: sin entregable no hay validación objetiva del progreso

Asimismo, se recomienda complementar este material con recursos adicionales (roadmaps, documentación oficial, cursos, videos y artículos técnicos). Un punto de partida útil para ampliar y ubicar conceptos son los siguientes roadmaps relacionados con AI, LLMs y Agents de roadmap.sh

- [Prompt Engineering Roadmap](https://roadmap.sh/prompt-engineering)
- [AI Engineer Roadmap](https://roadmap.sh/ai-engineer)
- [AI Agents Roadmap](https://roadmap.sh/ai-agents)

A continuación se listan recursos que la comunidad de Full Stack Engineers de Marvik recomienda para profundizar en el estudio:

- [Curso de Agentic IA](https://learn.deeplearning.ai/courses/agentic-ai/information)
- [Curso de AI Agents en LangGraph](https://www.deeplearning.ai/short-courses/ai-agents-in-langgraph/)
- [Curso de PyTorch for Deep Learning](https://learn.deeplearning.ai/specializations/pytorch-for-deep-learning-professional-certificate/information)

## Nota sobre TypeScript (referencia)

Aunque esta guía es **Python-first** por alineación con prácticas comunes del ecosistema y se recomienda fuertemente aprender Python para integrarse correctamente a la industria, también es posible considerar TypeScript en las implementaciones para consolidar la experiencia de producto y UI (streaming, componentes, integración Next.js) en un solo lenguaje de programación. La equivalencia conceptual para structured outputs y validación es Zod, y para integración web con streaming suele resultar práctico el uso de SDKs orientados a frontend.

La elección final debe siempre responder a necesidades del producto y capacidades del equipo, manteniendo como prioridad los principios de confiabilidad, control, medición y seguridad. Casi en la totalidad de los proyectos de esta guía se recomienda hacer con FastAPI + Pydantic (Python). Su equivalente en el ecosistema TypeScript es Next.js Route Handlers / Node API + Zod

# Capítulo 1: Primitivas de LLMs y Salidas Estructuradas (Structured Outputs)

## Objetivo de la semana

Construir las bases: realizar llamadas directas a un LLM y obtener salidas estructuradas (JSON) confiables, validadas de forma estricta, incorporando prácticas mínimas de resiliencia y observabilidad.

### Temas a aprender

- Terminología común: tokens, embeddings, inferencia, entrenamiento, RAG, LLMs. contexto, etc.
- Primitivas de interacción con LLMs: roles (system/user), contexto, límites de ventana y truncamiento.
- Parámetros de muestreo: temperature vs top_p (alcance y limitaciones).
- Structured outputs / JSON mode: garantías reales y fallas habituales.
- Modelado y validación: Pydantic (tipos, enums, modelos anidados, validadores) o Zod (en TS).
- Estrategias de recuperación ante errores: JSON inválido, campos faltantes, tipos incorrectos.
- Resiliencia: timeouts, retries con backoff, rate limiting básico.
- Costos y latencia: nociones de tokens y caching básico por request.

### Roadmap sugerido

Consulta en el [Prompt Engineering Roadmap](https://roadmap.sh/prompt-engineering) la sección de **Sampling Parameters** (Temperature, Top-P) y **Structured Outputs** para complementar el uso de Pydantic/Zod. En el [AI Agents Roadmap](https://roadmap.sh/ai-agents) la sección **LLM Fundamentals** y en el [AI Engineer Roadmap](https://roadmap.sh/ai-engineer) las secciones **Introduction** y **Pre-trained Models**

### Proyecto (GitHub): **Microservicio "Text Classifier"**

En la mayoría de los sistemas empresariales, el primer paso para procesar datos no estructurados es convertirlos en categorías accionables para la lógica de negocio. Este microservicio actúa como un "gateway inteligente": recibe texto plano (como correos de soporte, comentarios de usuarios o logs de error) y lo transforma en una salida estructurada y validada que el sistema puede procesar de forma determinista.

**Especificaciones de Interfaz (Contrato):**

- **Endpoint:** POST /classify
- **Input (JSON):**
  - content: El texto plano a analizar (string).
  - categories: Una lista de categorías permitidas (array de strings).
  - metadata: Información adicional opcional del origen (objeto).
- **Output (JSON):**
  - category: La categoría seleccionada (debe coincidir exactamente con la lista enviada).
  - confidence: Puntaje de confianza entre 0 y 1 (float).
  - reasoning: Breve explicación de por qué el LLM eligió esa categoría (string).

**Requisitos de Ingeniería**

- Validación Estricta: Todas las respuestas del LLM deben validarse contra un schema (Pydantic en Python o Zod en TypeScript) antes de ser devueltas al cliente.
- Resiliencia: El servicio debe implementar timeouts, reintentos con backoff exponencial y un manejo explícito de errores (ej. cuando el LLM devuelve un JSON inválido).
- Seguridad: Incluir una capa de sanitización de inputs para mitigar inyecciones básicas (Prompt Injection) antes de enviar el texto al modelo.
- Observabilidad: Cada request debe generar un correlation_id y logs estructurados que incluyan el consumo de tokens.
- README: El repositorio debe documentar cómo correr el servicio localmente, ejemplos de peticiones y los límites conocidos del modelo utilizado.

**Autovalidación Técnica:**

- ¿Puedo explicar la diferencia técnica entre los roles de system y user y cómo afectan el comportamiento del modelo?
- ¿Entiendo cuándo utilizar una temperature cercana a 0 versus valores más altos según el caso de uso (ej. clasificación vs. redacción)?
- ¿Mi microservicio es capaz de capturar y manejar una excepción de validación de **Pydantic/Zod** cuando el LLM devuelve un JSON con tipos incorrectos?
- ¿Implementé una lógica de reintentos con _backoff exponencial_ para manejar errores de límite de tasa (Rate Limits)?
- ¿Logro identificar el consumo de tokens y el correlation_id en los logs de cada petición?

# Capítulo 2: RAG v1 - Fundamentos Operativos

## Objetivo de la semana

Implementar un sistema RAG funcional con citas y política de abstención cuando no exista evidencia suficiente.

### Temas a aprender

- Embeddings: representación semántica, limitaciones y casos de fallo.
- Chunking: estrategias (tamaño, overlap, segmentación por estructura del documento).
- Metadata: diseño de campos útiles para filtrado y trazabilidad.
- Vector store en Postgres: pgvector, índices y métricas de similitud.
  - Hacemos mención a **Chroma** como alternativa escalables a **pgvector** cuando el volumen de documentos supera el millón de registros
- Retrieval: top-k, filtros por metadata y thresholds.
- Prompting para RAG: contexto como datos (delimitación), separación de instrucciones y evidencia.
- Grounding: citas, evidencia mínima y reglas para "no responder" cuando corresponde.

### Roadmap sugerido

### Sigue los nodos de Embeddings y Vector Databases del [AI Agents Roadmap](https://roadmap.sh/ai-agents) para entender la teoría detrás de pgvector

### Proyecto (GitHub): **RAG "Ask our docs" (v1)**

Las organizaciones pierden mucho tiempo buscando información en documentos técnicos internos. Este microservicio resuelve ese problema implementando una pipeline de recuperación básica: recibe una pregunta, busca los fragmentos más relevantes en una base de datos vectorial y genera una respuesta fundamentada.

**Especificaciones de Interfaz (Contrato):**

- **Endpoint:** POST /ask
- **Input (JSON):**
  - question: La duda del usuario (string).
  - collection_name: El set de documentos donde buscar (string).
- **Output (JSON):**
  - answer: La respuesta generada basada en los documentos (string).
  - sources: Lista de fragmentos utilizados con sus metadatos (array de objetos con id y path).

**Requisitos de Ingeniería:**

- **Política de Abstención:** Si no hay evidencia suficiente en los documentos, el modelo debe responder con un mensaje predefinido de "No tengo información suficiente".
- **Persistencia Vectorial:** Uso obligatorio de **pgvector** en Postgres para el almacenamiento de embeddings.
- **Implementación Python-first:** Idealmente con LlamaIndex o (aunque también se puede hacer en TypeScript - Prisma/Drizzle + [LangChain.js](http://langchain.js)\-)

**Autovalidación Técnica:**

- ¿Soy capaz de justificar la elección de una estrategia de chunking específica (ej. por tamaño fijo vs. por estructura) basada en el tipo de documento?
- ¿Comprendo cómo funciona la búsqueda semántica en pgvector y la diferencia entre métricas de similitud (ej. distancia coseno)?
- ¿Mi sistema devuelve correctamente las citas (IDs/Paths) de los documentos utilizados para generar la respuesta?
- ¿El modelo se abstiene de responder de forma consistente cuando la pregunta no tiene relación con los documentos proporcionados?
- ¿Puedo explicar por qué un threshold de similitud demasiado bajo puede inducir alucinaciones en un RAG?

# Capítulo 3: RAG v2 - Calidad, Recuperación y Evaluación

## Objetivo de la semana

Incrementar la precisión, reducir alucinaciones y establecer capas de control activas (Guardrails) para asegurar que las respuestas sean seguras, pertinentes y basadas estrictamente en la evidencia.

### Temas a aprender

- Reranking: conceptos, motivación e integración en la pipeline.
- Query rewriting/expansion: generación de consultas más efectivas para recuperación.
- Guardrails de Entrada (Input Guardrails):
  - Filtros de tópicos: Asegurar que la consulta sea relevante al dominio del negocio.
  - Detección de Jailbreaks y Prompt Injection avanzado en el contexto de RAG.
  - Anonimización de PII (Información Sensible): Filtrado de datos personales antes de enviarlos al modelo.
- Guardrails de Salida (Output Guardrails):
  - Groundedness/Faithfulness: Validación en tiempo real de que la respuesta no contiene información inventada fuera del contexto recuperado.
  - Relevancia de la respuesta: Asegurar que el modelo realmente responda a la duda del usuario y no evada la pregunta.
  - Control de formato: Forzar la estructura JSON o markdown requerida mediante validación programática (vía Guardrails AI, NeMo o lógica personalizada).
- Hybrid retrieval: combinación de semántico y keyword (cuando aplica).
- Routing: decisión de estrategia (RAG vs tools vs respuesta directa).
- Evaluación de retrieval: recall@k, MRR, coverage y "answerability".
- Golden set: construcción y versionado de dataset (150-300 preguntas).
- Evals automatizados: checks deterministas (formato, citas) + LLM-as-a-judge con criterios.

### Roadmap sugerido

### Estudia el nodo Model Evaluation del [AI Engineer Roadmap](https://roadmap.sh/ai-engineer) para comparar métricas como Recall@k con los resultados de tus Golden Sets

También revisa la documentación de [**Guardrails AI**](https://www.guardrailsai.com/docs) o [**NeMo Guardrails**](https://www.google.com/url?sa=E&source=gmail&q=https://docs.nvidia.com/deeplearning/nemo/guardrails/index.html) para entender la implementación de railes de seguridad.

### Proyecto (GitHub): **RAG service (v2) con evaluación reproducible**

El sistema v1 es funcional pero propenso a alucinaciones y consultas fuera de dominio. Esta versión mejora la precisión mediante técnicas de refinamiento de búsqueda y añade una capa de "raíles de seguridad" (Guardrails) para garantizar respuestas seguras y pertinentes.

**Especificaciones de Interfaz (Contrato):**

- **Endpoint:** POST /ask-pro
- **Input (JSON):**
  - question: La duda del usuario (string).
  - debug_mode: Si se deben incluir métricas de evaluación en la respuesta (boolean).
- **Output (JSON):**
  - answer: Respuesta refinada y validada (string).
  - guardrails_status: Resultado de los filtros de entrada y salida (objeto: passed, triggered_rules).
  - metrics: (Opcional) Latencia y puntaje de _groundedness_.

**Requisitos de Ingeniería:**

- **Capa de Control Activa:** Implementar al menos dos guardrails de salida para detectar alucinaciones y un filtro de entrada para rechazar temas fuera de dominio (ej. política).
- **Evaluación Automatizada:** Pipeline "one-command" que compare cuantitativamente la v2 frente a la v1 usando un _Golden Set_ de 30-50 preguntas.

**Autovalidación Técnica:**

- ¿Entiendo por qué el _Reranking_ es crucial después de una búsqueda vectorial inicial para mejorar la precisión?
- ¿Puedo explicar cómo un _Input Guardrail_ protege mi sistema contra intentos de _Jailbreak_ o temas fuera de dominio?
- ¿He validado en tiempo real la "Fidelidad" (_Groundedness_) de una respuesta usando herramientas como **Guardrails AI** o **NeMo**?
- ¿Tengo un _Golden Set_ de preguntas y soy capaz de ejecutar una evaluación "one-command" para obtener métricas como _Recall@k_?
- ¿Puedo comparar cuantitativamente si los cambios en el prompt o parámetros mejoraron o empeoraron mi sistema v2 respecto al v1?

# Capítulo 4: Tool Calling con Contratos y Controles

## Objetivo de la semana

Integrar herramientas (DB/APIs/utilidades) mediante tool/function calling con contratos claros, validación estricta, auditoría, y límites operativos (pasos/tokens/timeout), con deny-by-default.

### Temas a aprender

- Tool/function calling: definición de herramientas mediante schemas y parsing robusto.
- Diseño de herramientas: contratos (inputs/outputs), estabilidad de interfaces, versionado simple.
- Idempotencia y efectos colaterales: diferenciación entre read-only y write; mecanismos de protección.
- Controles: allowlist, permisos por contexto y "deny by default".
- Orquestación: loop controlado con max steps, max tokens/costo y condiciones de parada.
- Observabilidad mínima: registro de tool calls (inputs/outputs), errores y resultados.
- Fallbacks: estrategias ante fallas (reintentos, alternativas y respuestas seguras).

### Roadmap sugerido

### En el [AI Agents Roadmap](https://roadmap.sh/ai-agents), revisá el nodo Acting / Tool Invocation para profundizar en el diseño de interfaces de herramientas

### Proyecto (GitHub): **Assistant con 3 herramientas y presupuestos**

Un LLM aislado no puede realizar acciones. Este proyecto construye un asistente para una plataforma de retail que puede consultar inventarios reales, calcular precios complejos y buscar información externa, todo bajo un control estricto de seguridad y costos.

**Especificaciones de Interfaz (Contrato):**

- **Endpoint:** POST /assistant/chat
- **Input (JSON):**
  - message: Instrucción del usuario que requiere el uso de herramientas (string).
  - user_metadata: Permisos y contexto del usuario (objeto).
- **Output (JSON):**
  - response: Respuesta final tras la ejecución de herramientas (string).
  - execution_log: Detalle de qué herramientas se llamaron y sus resultados (array de objetos).

**Requisitos de Ingeniería:**

- **Control de Presupuesto:** Configurar un máximo de pasos (_max steps_) y un límite de tokens/costo por cada petición para evitar loops infinitos o gastos excesivos.
- **Deny-by-default:** Las herramientas (DB, HTTP) deben operar bajo una lista blanca de permisos y dominios permitidos

**Autovalidación Técnica:**

- ¿Mis definiciones de herramientas (_Tool Schemas_) son lo suficientemente claras para que el LLM entienda cuándo y cómo llamarlas?
- ¿Implementé mecanismos de protección para evitar que herramientas con "efectos colaterales" (escritura) se ejecuten sin validación?
- ¿Mi código detecta y rompe un loop infinito de llamadas a herramientas mediante el control de max_steps?
- ¿Registro el input y output detallado de cada herramienta para facilitar auditorías y debugging?
- ¿Utilizo una política de "Deny-by-default" para restringir el acceso del asistente a recursos no autorizados?

# Capítulo 5: Workflows Deterministas (State Machines)

## Objetivo de la semana

Construir un proceso multi-step controlado y verificable, evitando agentes autónomos no deterministas.

### Temas a aprender

- Patrones de orquestación: Router→especialistas, Planner/Executor, ReAct (con límites).
- Estado explícito: diseño de state object, persistencia y versionado.
- Validación por nodo: schemas por etapa y calidad por paso.
- Condiciones de parada: max steps, detección de falta de progreso, gates de calidad.
- Recovery: retries por nodo, fallbacks y rutas de "manual review".
- LangGraph: nodos, edges, transiciones y ejecución.

### Roadmap sugerido

Revisa **Agent Architectures** y el **patrón ReAct** en el [AI Agents Roadmap](https://roadmap.sh/ai-agents) para entender cómo LangGraph ayuda a estructurar estos ciclos.

### Proyecto (GitHub): **Workflow de investigación controlado**

Los agentes autónomos suelen ser erráticos. Este proyecto implementa un "Analista de Investigación" que sigue una serie de pasos estrictos y verificables: desde la recuperación de datos hasta la redacción y revisión final de un reporte técnico.

**Especificaciones de Interfaz (Contrato):**

- **Endpoint:** POST /research
- **Input (JSON):**
  - topic: El tema a investigar (string).
- **Output (JSON):**
  - final_report: El documento redactado con citas verificadas (string).
  - workflow_trace: Log de los estados por los que pasó la máquina (array de estados: retrieving, extracting, writing, reviewing).

**Requisitos de Ingeniería:**

- **Validación por Nodo:** Cada etapa del flujo debe validar su salida contra un schema antes de pasar a la siguiente (State Machine).
- **Orquestación Nativa:** Uso de **LangGraph** idealmente con Python (aunque también se puede usar **XState/**[**LangGraph.js**](http://langgraph.js) en TypeScript) para manejar la lógica de transiciones y persistencia del estado.

**Autovalidación Técnica:**

- ¿Puedo explicar la ventaja de una Máquina de Estados (**State Machine**) sobre un agente totalmente autónomo en términos de fiabilidad?
- ¿Mi objeto de estado (_State Object_) persiste correctamente la información necesaria entre las diferentes etapas del flujo?
- ¿He definido condiciones de parada claras que detectan cuando el flujo no está progresando?
- ¿Cada nodo del workflow valida su entrada y salida contra un contrato estricto antes de pasar al siguiente paso?
- ¿Soy capaz de visualizar el grafo de ejecución (nodos y aristas) de mi investigación controlada?

# Capítulo 6: LLMOps, Seguridad y Deploys

## Objetivo de la semana

Operar un sistema con estándares de producción: trazabilidad end-to-end, métricas, evaluación continua, seguridad y despliegue con controles.

### Temas a aprender

- Tracing end-to-end: request → retrieval → prompt → tool calls → output (correlation ids).
- Métricas operativas: latencia p50/p95, costo por request, tool-fail rate, abstention rate.
- Evals continuos: regression tests en CI usando el golden set.
- Seguridad (prompt injection en RAG): separación estricta de instrucciones y datos, delimitación, allowlists, deny by default.
- Privacidad: criterios de logging (qué registrar y qué no), manejo de datos sensibles.
- Protección de servicio: rate limiting por usuario, cuotas, controles anti-abuso.
- Despliegue: staging, feature flags, configuración por entorno y rollback.

### Roadmap sugerido

### Explora la sección de AI Safety and Ethics del [Prompt Engineering Roadmap](https://roadmap.sh/prompt-engineering) para fortalecer tu suite de tests contra Prompt Injection

### Proyecto (GitHub): **Hardening + Observabilidad + Deploy**

Este proyecto final consiste en llevar el Workflow del Capítulo 5 a un estándar de grado de producción, implementando trazabilidad total, monitoreo de métricas operativas y una pipeline de CI/CD que garantice que ninguna actualización degrade la calidad del servicio.

**Especificaciones de Interfaz (Contrato):**

- **Headers:** Requiere X-Correlation-ID obligatorio para tracing.
- **Input/Output:** Mantiene el contrato del Capítulo 5 pero añade metadatos de telemetría.

**Requisitos de Ingeniería:**

- **Tracing Cloud Agnostic:** Integrar **LangSmith**, **OTel** o **Langfuse** corriendo en Docker para rastrear cada paso de la cadena (prompt -> tool -> output).
- **Dashboard de Métricas:** Visualización de latencia p95, costo por request y tasa de abstención.
- **Pipeline CI con Evals:** Automatizar tests de regresión en el proceso de despliegue para validar que los cambios no introduzcan alucinaciones o inyecciones de prompt.

**Autovalidación Técnica:**

- ¿Puedo seguir el rastro de una petición completa desde el prompt inicial hasta la salida final usando un _trace_ en **Langfuse/LangSmith**?
- ¿Sé cómo identificar cuellos de botella mediante la medición de la latencia p95 en mi pipeline de IA?
- ¿Implementé una suite de tests automatizados que detecte intentos de _Prompt Injection_ antes de cada despliegue?
- ¿Mi sistema oculta o anonimiza datos sensibles (PII) en los logs de producción de acuerdo a las políticas de privacidad?
- ¿La pipeline de CI/CD bloquea un despliegue si los _Regression Tests_ muestran una caída en la calidad de las respuestas?

# Anexo: Especialización y Modelos Propios

## Objetivo

Transicionar de un consumidor de APIs a un arquitecto de soluciones de IA soberanas y optimizadas.

Este bloque está diseñado para ingenieros que han completado el ciclo de 6 semanas y buscan optimizar infra o especializar modelos.

## 1\. Fine-tuning y Modelos Especializados

- Técnicas de Adaptación: Cuándo el RAG no es suficiente y se requiere LoRA / QLoRA para ajustar el comportamiento o el conocimiento de dominio.
- Manejo de Contexto: Estrategias para Deep Context (ej. LongRoPE) y manejo de ventanas extendidas más allá del truncamiento básico.
- IA Multimodal: Integración de modelos de visión y audio en pipelines de ingeniería.

## 2\. Infraestructura y Hosting de Modelos (Self-Hosting)

- Servidores de Inferencia: Uso de vLLM y TGI para optimizar el throughput en producción.
- Desarrollo Local: Uso de Ollama para prototipado rápido sin latencia de red ni costos de API.
- Optimización de Costos: Estrategias de Batching y Caching semántico para reducir el gasto operativo.

## 3\. Ecosistema de Agentes y Observabilidad Enterprise

- Sistemas Multi-Agente: Orquestación de grafos complejos donde múltiples agentes colaboran (especialistas vs. generalistas).
- Observabilidad Avanzada: Integración con LangSmith para debugging fino y OpenTelemetry (OTel) para trazabilidad compatible con estándares de infra tradicional.
