# F05 — Prototipo e historial de clasificación

## Alcance y decisiones

La interfaz reutiliza el servicio de clasificación y los Pipelines E1 y E4 de F04.
No entrena modelos ni lee el corpus desde MySQL. La huella SHA-256 del Joblib se
contrasta con `resultados/evaluacion_final/reproducibilidad.json` antes de cargar
el archivo; solo deben cargarse artefactos locales confiables. La clasificación
se realiza en inglés, idioma del corpus. Se muestran la predicción y la
distribución de probabilidades para las cinco categorías por modelo. E1 se
identifica como principal según F03; las probabilidades no garantizan aciertos.

La base `clasificador_requisitos_v2` es independiente de la base histórica
`clasificador_requisitos`. No se ejecuta DROP ni se migra o importa el corpus.
Cada consulta guarda dos filas en una transacción InnoDB, un UUID común y una
restricción de unicidad por consulta y modelo. Se almacenan texto introducido,
algoritmo, configuración, categoría, probabilidad, distribución JSON y fecha.
La aplicación no requiere MySQL para ejecutar los experimentos ni para clasificar
si se utiliza el modo sin persistencia. No se registran credenciales en Git.

## Validación en Windows (PowerShell)

Desde la raíz del repositorio, con el entorno virtual activado:

```powershell
python -m unittest discover -s pruebas -v
python principal.py interfaz --sin-mysql
```

Probar texto vacío, palabras desconocidas, un requisito en inglés, y el botón
Limpiar. Confirmar que la distribución muestra cinco filas para ambos modelos.
Los ejemplos manuales no forman parte de la evaluación científica de F04.

Para habilitar el historial, usar MySQL Server (no solo Workbench) y ejecutar
`sql/esquema.sql` en MySQL Workbench o desde el cliente `mysql` con una cuenta
que pueda crear la base y tablas. En el cliente de consola puede utilizarse:

```powershell
mysql -u root -p --execute="SOURCE sql/esquema.sql"
```

Configurar variables en la sesión de PowerShell (usar una cuenta local con
permisos mínimos de INSERT/SELECT en la base v2 para la aplicación):

```powershell
$cred = Get-Credential -UserName "root" -Message "Credenciales MySQL locales"
$env:MYSQL_HOST = "localhost"
$env:MYSQL_PORT = "3306"
$env:MYSQL_USER = $cred.UserName
$env:MYSQL_PASSWORD = $cred.GetNetworkCredential().Password
python principal.py interfaz
Remove-Item Env:MYSQL_PASSWORD
Remove-Variable cred
```

El ejemplo usa root solo para facilitar la validación local; no debe emplearse
una cuenta administrativa en producción. No compartir valores de contraseña.
Introducir un requisito de demostración propio en inglés y verificar que se
muestra «Clasificaciones guardadas en MySQL». Consultar desde Workbench:

```sql
USE clasificador_requisitos_v2;
SHOW CREATE TABLE clasificaciones;
SELECT consulta, modelo, configuracion, categoria, probabilidad,
       JSON_LENGTH(probabilidades) AS categorias, fecha
FROM clasificaciones ORDER BY id DESC LIMIT 10;
SELECT consulta, COUNT(*) AS resultados
FROM clasificaciones GROUP BY consulta ORDER BY MAX(id) DESC LIMIT 5;
```

Esperar dos resultados por consulta y cinco categorías en el JSON. Probar una
consulta con MySQL no disponible: las predicciones deben permanecer visibles y
el estado debe indicar que no se guardaron. No es necesario detener el servidor:
se puede configurar temporalmente un puerto sin servicio, volver a iniciar la
interfaz y restaurar el puerto después. No almacenar requisitos confidenciales.

## Evidencia de aceptación local (6 de diciembre de 2026)

Entorno Windows, servicio MySQL80 activo y puerto local 3306 accesible.
El esquema `clasificador_requisitos_v2` se creó mediante Workbench. El comando
`python -m unittest discover -s pruebas -v` aprobó 66 pruebas en 22.960 s.
Las pruebas de persistencia automatizadas utilizan dobles; la integración real
se comprobó aparte mediante la aplicación y las consultas en Workbench.
Se abrió la interfaz tanto sin MySQL como con historial habilitado.

### Casos de demostración

Los siguientes requisitos fueron redactados para la demostración y no se
incorporan a las métricas de F04. Las categorías esperadas son interpretaciones
manuales según el atributo predominante, no etiquetas del corpus original.

| Caso (texto en inglés) | Categoría esperada | E1: categoría / probabilidad | E4: categoría / probabilidad |
|---|---|---|---|
| The system shall encrypt sensitive user information. | Seguridad | Funcional / 56.5490 % | Funcional / 88.0000 % |
| The application shall respond to requests within two seconds. | Rendimiento | Rendimiento / 94.9237 % | Rendimiento / 58.0000 % |
| The system shall allow users to create and update their profiles. | Funcional | Funcional / 98.4936 % | Funcional / 82.0000 % |

Las probabilidades ganadoras proceden de la consulta SQL, redondeadas a seis
cifras decimales en la base. La interfaz presenta una cifra decimal porcentual.
En el caso de seguridad, E1 asignó 37.2 % a seguridad y E4 asignó 8.0 %, pero
ambos seleccionaron funcional. El requisito expresa una acción del sistema con
una finalidad de seguridad; la confusión es compatible con los errores entre
clases observados en F04, sin demostrar su causa lingüística. Una predicción con
probabilidad alta puede ser incorrecta. No se ajustaron los modelos a estos
casos ni se interpreta el resultado de tres ejemplos como una métrica general.

### Evidencia gráfica y persistencia

- [Caso seguridad (error de ambos modelos)](evidencias/f05/01_seguridad.webp)
- [Caso rendimiento (acierto de ambos)](evidencias/f05/02_rendimiento.webp)
- [Caso funcional (acierto de ambos)](evidencias/f05/03_funcional.webp)
- [Seis registros guardados, cinco categorías JSON por registro](evidencias/f05/04_registros_mysql.webp)
- [Tres UUID de consulta, dos filas por UUID](evidencias/f05/05_agrupacion_mysql.webp)

Las capturas muestran el mensaje de guardado exitoso y la consulta de MySQL
confirma las configuraciones E1 y E4, las categorías y probabilidades ganadoras
coherentes con la interfaz. Son tres consultas independientes con dos filas
cada una. No se ha verificado el contenido de cada clave JSON mediante una
consulta adicional, ni se ha ejecutado una caída real del servidor; el rollback,
el rechazo de entradas y la conservación de resultados ante errores se cubren
mediante las pruebas automatizadas. No se modifica el corpus ni se reentrenan
los modelos. Se conserva la interfaz actual sin cambios estéticos adicionales.

Estado: integración funcional local aprobada; pendiente publicación del commit
consolidado por el autor. F06 prepara el notebook reproducible y artículo.
