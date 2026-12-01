import os
import json
import uuid
import time
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone, timedelta
from io import BytesIO

import pathlib
import threading
from collections import defaultdict, deque

import psycopg2
from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, Response
from kafka import KafkaProducer
from minio import Minio

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s'
)
logger = logging.getLogger('api-gateway')

KAFKA_BOOTSTRAP        = os.environ.get('KAFKA_BOOTSTRAP_SERVERS', 'kafka:29092')
PRODUCE_TOPIC          = os.environ.get('KAFKA_PRODUCE_TOPIC',     'images.raw')
POSTGRES_URL           = os.environ.get('POSTGRES_URL', 'postgresql://faceuser:facepass@postgres:5432/facedb') \
                             .replace('postgresql+asyncpg://', 'postgresql://')
MINIO_ENDPOINT         = os.environ.get('MINIO_ENDPOINT',        'minio:9000')
MINIO_PUBLIC_ENDPOINT  = os.environ.get('MINIO_PUBLIC_ENDPOINT', 'host.docker.internal:9000')
MINIO_ACCESS           = os.environ.get('MINIO_ACCESS_KEY', 'minioadmin')
MINIO_SECRET           = os.environ.get('MINIO_SECRET_KEY', 'minioadmin')
MINIO_BUCKET_RAW       = os.environ.get('MINIO_BUCKET_RAW',       'raw-images')
MINIO_BUCKET_PROCESSED = os.environ.get('MINIO_BUCKET_PROCESSED', 'processed-images')
MINIO_BUCKET_FACES     = os.environ.get('MINIO_BUCKET_FACES',     'face-crops')
MINIO_SECURE           = os.environ.get('MINIO_SECURE', 'false').lower() == 'true'
PRESIGNED_EXPIRY       = int(os.environ.get('MINIO_PRESIGNED_URL_EXPIRY', '3600'))

# ── Ajustes para despliegue público ──────────────────────────
ALLOWED_ORIGINS    = [o.strip() for o in os.environ.get('ALLOWED_ORIGINS', '*').split(',') if o.strip()]
MAX_UPLOAD_BYTES   = int(float(os.environ.get('MAX_UPLOAD_MB', '10')) * 1024 * 1024)
RATE_LIMIT_PER_MIN = int(os.environ.get('RATE_LIMIT_PER_MIN', '0'))    # 0 = sin límite
RETENTION_MINUTES  = int(os.environ.get('RETENTION_MINUTES', '0'))     # 0 = no borrar imágenes
ENABLE_LIST        = os.environ.get('ENABLE_LIST', 'true').lower() == 'true'

kafka_producer: KafkaProducer | None = None
minio_client:        Minio | None = None  # operaciones internas
minio_public_client: Minio | None = None  # generación de presigned URLs públicas


def build_kafka_producer() -> KafkaProducer:
    for attempt in range(15):
        try:
            p = KafkaProducer(
                bootstrap_servers=KAFKA_BOOTSTRAP,
                value_serializer=lambda v: json.dumps(v).encode('utf-8'),
                key_serializer=lambda k: k.encode('utf-8') if k else None,
            )
            logger.info('Kafka productor conectado')
            return p
        except Exception as exc:
            logger.warning(f'Kafka no disponible (intento {attempt + 1}): {exc}')
            time.sleep(4)
    raise RuntimeError('No se pudo conectar al productor Kafka')


def ensure_minio_buckets(client: Minio):
    for bucket in [MINIO_BUCKET_RAW, MINIO_BUCKET_PROCESSED, MINIO_BUCKET_FACES]:
        if not client.bucket_exists(bucket):
            client.make_bucket(bucket)
            logger.info(f'Bucket MinIO creado: {bucket}')
        else:
            logger.info(f'Bucket MinIO ya existe: {bucket}')


@asynccontextmanager
async def lifespan(app: FastAPI):
    global kafka_producer, minio_client, minio_public_client
    kafka_producer       = build_kafka_producer()
    minio_client         = Minio(MINIO_ENDPOINT, access_key=MINIO_ACCESS,
                                 secret_key=MINIO_SECRET, secure=MINIO_SECURE)
    minio_public_client  = Minio(MINIO_PUBLIC_ENDPOINT, access_key=MINIO_ACCESS,
                                 secret_key=MINIO_SECRET, secure=MINIO_SECURE, region="us-east-1")  # región fija: evita una petición de red al firmar
    ensure_minio_buckets(minio_client)
    if RETENTION_MINUTES > 0:
        threading.Thread(target=_retention_loop, daemon=True).start()
        logger.info(f'Borrado automático de imágenes tras {RETENTION_MINUTES} min')
    logger.info('API Gateway listo')
    yield
    kafka_producer.close()


app = FastAPI(title='API Gateway — Pixelado de Menores', lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_db():
    return psycopg2.connect(POSTGRES_URL)


def _make_presigned(bucket: str, path: str) -> str:
    try:
        return minio_public_client.presigned_get_object(
            bucket, path, expires=timedelta(seconds=PRESIGNED_EXPIRY)
        )
    except Exception:
        return f'http://{MINIO_PUBLIC_ENDPOINT}/{bucket}/{path}'


def _object_path(url: str | None, bucket: str) -> str | None:
    """Extrae la ruta del objeto a partir de una URL de MinIO guardada en BD."""
    marker = f'/{bucket}/'
    if url and marker in url:
        return url.split(marker, 1)[1].split('?')[0]
    return None


def _public_url(request: Request, path: str) -> str:
    return str(request.base_url).rstrip('/') + path


def _retention_loop():
    """Borra de MinIO las imágenes con más de RETENTION_MINUTES de antigüedad."""
    while True:
        limite = datetime.now(timezone.utc) - timedelta(minutes=RETENTION_MINUTES)
        for bucket in [MINIO_BUCKET_RAW, MINIO_BUCKET_PROCESSED, MINIO_BUCKET_FACES]:
            try:
                viejos = [o.object_name for o in minio_client.list_objects(bucket, recursive=True)
                          if o.last_modified and o.last_modified < limite]
                for name in viejos:
                    minio_client.remove_object(bucket, name)
                if viejos:
                    logger.info(f'Retención: {len(viejos)} objeto(s) borrados de {bucket}')
            except Exception as exc:
                logger.warning(f'Retención: error limpiando {bucket}: {exc}')
        time.sleep(300)


_rate_hits: dict[str, deque] = defaultdict(deque)
_rate_lock = threading.Lock()


def _check_rate_limit(ip: str):
    if RATE_LIMIT_PER_MIN <= 0:
        return
    now = time.monotonic()
    with _rate_lock:
        hits = _rate_hits[ip]
        while hits and now - hits[0] > 60:
            hits.popleft()
        if len(hits) >= RATE_LIMIT_PER_MIN:
            raise HTTPException(status_code=429, detail='Demasiadas imágenes seguidas, espera un minuto')
        hits.append(now)


def _detect_image_ext(data: bytes) -> str | None:
    """Identifica el formato por su firma real, sin fiarse del nombre del fichero."""
    if data[:3] == b'\xff\xd8\xff':
        return 'jpg'
    if data[:8] == b'\x89PNG\r\n\x1a\n':
        return 'png'
    if data[:4] == b'RIFF' and data[8:12] == b'WEBP':
        return 'webp'
    return None


_MEDIA_TYPES = {'jpg': 'image/jpeg', 'jpeg': 'image/jpeg', 'png': 'image/png', 'webp': 'image/webp'}


def _stream_object(bucket: str, path: str) -> Response:
    """Sirve una imagen de MinIO a través de la API (MinIO no se expone a Internet)."""
    try:
        resp = minio_client.get_object(bucket, path)
        try:
            data = resp.read()
        finally:
            resp.close()
            resp.release_conn()
    except Exception:
        raise HTTPException(status_code=404, detail='Imagen no disponible (puede haber caducado)')
    media_type = _MEDIA_TYPES.get(path.rsplit('.', 1)[-1].lower(), 'application/octet-stream')
    return Response(content=data, media_type=media_type, headers={'Cache-Control': 'private, max-age=600'})


def insertar_solicitud(guid: str, url_original: str) -> int:
    conn = get_db()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """INSERT INTO Solicitud
                   (GUID_Solicitud, URL_Imagen_Original, Inicio_Solicitud, Estado)
                   VALUES (%s, %s, %s, 'PENDING')
                   RETURNING Id_Solicitud""",
                (guid, url_original, datetime.now(timezone.utc)),
            )
            id_solicitud = cur.fetchone()[0]
        conn.commit()
        return id_solicitud
    finally:
        conn.close()


def _row_to_dict(row) -> dict:
    (id_sol, guid, url_original, id_fichero,
     inicio, fin,
     ini_caras, fin_caras,
     ini_edad, fin_edad,
     ini_pix, fin_pix,
     ini_alm, fin_alm,
     total, pixeladas, estado) = row

    def ms(a, b):
        return int((b - a).total_seconds() * 1000) if a and b else None

    return {
        'id_solicitud':       id_sol,
        'guid_solicitud':     guid,
        'estado':             estado,
        'url_imagen_original': url_original,
        'url_resultado':      id_fichero,
        'timestamps': {
            'inicio_solicitud':        inicio.isoformat()    if inicio    else None,
            'fin_solicitud':           fin.isoformat()       if fin       else None,
            'inicio_deteccion_caras':  ini_caras.isoformat() if ini_caras else None,
            'fin_deteccion_caras':     fin_caras.isoformat() if fin_caras else None,
            'inicio_edad':             ini_edad.isoformat()  if ini_edad  else None,
            'fin_edad':                fin_edad.isoformat()  if fin_edad  else None,
            'inicio_pixelado':         ini_pix.isoformat()   if ini_pix   else None,
            'fin_pixelado':            fin_pix.isoformat()   if fin_pix   else None,
            'inicio_almacenamiento':   ini_alm.isoformat()   if ini_alm   else None,
            'fin_almacenamiento':      fin_alm.isoformat()   if fin_alm   else None,
        },
        'metricas': {
            'num_imagenes_total':          total,
            'num_imagenes_pixeladas':      pixeladas,
            'duracion_total_ms':           ms(inicio, fin),
            'duracion_deteccion_caras_ms': ms(ini_caras, fin_caras),
            'duracion_edad_ms':            ms(ini_edad, fin_edad),
            'duracion_pixelado_ms':        ms(ini_pix, fin_pix),
            'duracion_almacenamiento_ms':  ms(ini_alm, fin_alm),
        },
    }


_SELECT_SOLICITUD = """
    SELECT Id_Solicitud, GUID_Solicitud, URL_Imagen_Original, Id_Fichero,
           Inicio_Solicitud, Fin_Solicitud,
           Inicio_Deteccion_Caras, Fin_Deteccion_Caras,
           Inicio_Edad, Fin_Edad,
           Inicio_Pixelado, Fin_Pixelado,
           Inicio_Almacenamiento_Solicitud, Fin_Almacenamiento_Solicitud,
           Num_Imagenes_Total, Num_Imagenes_Pixeladas, Estado
    FROM Solicitud
"""


def consultar_solicitud(guid: str, request: Request) -> dict | None:
    conn = get_db()
    try:
        with conn.cursor() as cur:
            cur.execute(_SELECT_SOLICITUD + 'WHERE GUID_Solicitud = %s', (guid,))
            row = cur.fetchone()
    finally:
        conn.close()

    if not row:
        return None

    result = _row_to_dict(row)

    conn3 = get_db()
    try:
        with conn3.cursor() as cur:
            cur.execute(
                "SELECT AVG(Escore) FROM Imagenes WHERE Id_Solicitud = %s AND Escore IS NOT NULL",
                (result['id_solicitud'],)
            )
            row = cur.fetchone()
            result['metricas']['confianza_general'] = round(float(row[0]), 4) if row and row[0] is not None else None
    finally:
        conn3.close()

    # Las imágenes se sirven a través de la API, no con URLs firmadas de MinIO
    result['url_imagen_original'] = _public_url(request, f'/images/{guid}/original')
    if result['estado'] == 'COMPLETED' and result['url_resultado']:
        result['url_resultado'] = _public_url(request, f'/images/{guid}/resultado')

    return result


def listar_solicitudes(limit: int, offset: int, estado: str | None) -> dict:
    conn = get_db()
    try:
        with conn.cursor() as cur:
            if estado:
                cur.execute(
                    _SELECT_SOLICITUD + 'WHERE Estado = %s ORDER BY Id_Solicitud DESC LIMIT %s OFFSET %s',
                    (estado.upper(), limit, offset),
                )
            else:
                cur.execute(
                    _SELECT_SOLICITUD + 'ORDER BY Id_Solicitud DESC LIMIT %s OFFSET %s',
                    (limit, offset),
                )
            rows = cur.fetchall()
            cur.execute(
                'SELECT COUNT(*) FROM Solicitud' + (' WHERE Estado = %s' if estado else ''),
                (estado.upper(),) if estado else (),
            )
            total = cur.fetchone()[0]
    finally:
        conn.close()

    return {'total': total, 'limit': limit, 'offset': offset,
            'solicitudes': [_row_to_dict(r) for r in rows]}


def consultar_cara(guid: str, num_cara: int, request: Request) -> dict | None:
    conn = get_db()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """SELECT i.Id_Imagen, i.Num_Cara, i.URL_Imagen,
                          i.x, i.y, i.w, i.h,
                          i.Edad, i.Es_Menor, i.Escore, i.Estado
                   FROM Imagenes i
                   JOIN Solicitud s ON s.Id_Solicitud = i.Id_Solicitud
                   WHERE s.GUID_Solicitud = %s AND i.Num_Cara = %s""",
                (guid, num_cara),
            )
            row = cur.fetchone()
    finally:
        conn.close()

    if not row:
        return None

    id_imagen, n_cara, url_imagen, x, y, w, h, edad, es_menor, escore, estado = row

    # El recorte se sirve a través de la API
    if url_imagen:
        url_imagen = _public_url(request, f'/images/{guid}/cara/{n_cara}/imagen')

    return {
        'id_imagen':  id_imagen,
        'num_cara':   n_cara,
        'url_imagen': url_imagen,
        'bbox':       {'x': x, 'y': y, 'w': w, 'h': h},
        'edad':       edad,
        'es_menor':   es_menor,
        'escore':     float(escore) if escore is not None else None,
        'estado':     estado,
    }


# ── Endpoints ────────────────────────────────────────────────

@app.get('/health')
def health():
    return {'status': 'ok'}


@app.post('/images', status_code=202)
def upload_image(request: Request, file: UploadFile = File(...)):
    _check_rate_limit(request.client.host if request.client else 'unknown')

    content = file.file.read(MAX_UPLOAD_BYTES + 1)
    if not content:
        raise HTTPException(status_code=400, detail='Fichero vacío')
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f'La imagen supera {MAX_UPLOAD_BYTES // (1024 * 1024)} MB')

    ext = _detect_image_ext(content)
    if ext is None:
        raise HTTPException(status_code=415, detail='Formato no soportado: usa JPG, PNG o WEBP')

    guid       = str(uuid.uuid4())
    minio_path = f'{guid}.{ext}'

    try:
        minio_client.put_object(
            MINIO_BUCKET_RAW, minio_path,
            BytesIO(content), len(content),
            content_type=_MEDIA_TYPES[ext],
        )
        logger.info(f'[{guid}] Imagen subida a MinIO → {minio_path}')
    except Exception as exc:
        logger.error(f'Error subiendo a MinIO: {exc}')
        raise HTTPException(status_code=500, detail='Error al almacenar la imagen')

    url_original = _make_presigned(MINIO_BUCKET_RAW, minio_path)

    try:
        id_solicitud = insertar_solicitud(guid, url_original)
        logger.info(f'[{guid}] Solicitud creada en BD con id={id_solicitud}')
    except Exception as exc:
        logger.error(f'Error insertando en BD: {exc}')
        raise HTTPException(status_code=500, detail='Error al registrar la solicitud')

    evento = {
        'guid_solicitud':   guid,
        'id_solicitud':     id_solicitud,
        'minio_bucket':     MINIO_BUCKET_RAW,
        'minio_path':       minio_path,
        'fichero_original': file.filename,
        'timestamp':        datetime.now(timezone.utc).isoformat(),
    }
    kafka_producer.send(PRODUCE_TOPIC, key=guid, value=evento)
    kafka_producer.flush()
    logger.info(f'[{guid}] Evento publicado en {PRODUCE_TOPIC}')

    return {'guid_solicitud': guid, 'id_solicitud': id_solicitud, 'estado': 'PENDING'}


@app.get('/images')
def listar_imagenes(limit: int = 20, offset: int = 0, estado: str | None = None):
    if not ENABLE_LIST:
        raise HTTPException(status_code=404, detail='Listado deshabilitado')
    return listar_solicitudes(min(limit, 100), offset, estado)


@app.get('/images/{guid}')
def get_resultado(guid: str, request: Request):
    result = consultar_solicitud(guid, request)
    if result is None:
        raise HTTPException(status_code=404, detail='Solicitud no encontrada')
    return result


def _solicitud_raw_path(guid: str) -> str:
    conn = get_db()
    try:
        with conn.cursor() as cur:
            cur.execute('SELECT URL_Imagen_Original FROM Solicitud WHERE GUID_Solicitud = %s', (guid,))
            row = cur.fetchone()
    finally:
        conn.close()
    path = _object_path(row[0], MINIO_BUCKET_RAW) if row else None
    if not path:
        raise HTTPException(status_code=404, detail='Solicitud no encontrada')
    return path


@app.get('/images/{guid}/original')
def get_imagen_original(guid: str):
    return _stream_object(MINIO_BUCKET_RAW, _solicitud_raw_path(guid))


@app.get('/images/{guid}/resultado')
def get_imagen_resultado(guid: str):
    # La imagen procesada se guarda con la misma ruta que la original
    return _stream_object(MINIO_BUCKET_PROCESSED, _solicitud_raw_path(guid))


@app.get('/images/{guid}/cara/{num_cara}')
def get_cara(guid: str, num_cara: int, request: Request):
    result = consultar_cara(guid, num_cara, request)
    if result is None:
        raise HTTPException(status_code=404, detail='Cara no encontrada')
    return result


@app.get('/images/{guid}/cara/{num_cara}/imagen')
def get_cara_imagen(guid: str, num_cara: int):
    conn = get_db()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """SELECT i.URL_Imagen FROM Imagenes i
                   JOIN Solicitud s ON s.Id_Solicitud = i.Id_Solicitud
                   WHERE s.GUID_Solicitud = %s AND i.Num_Cara = %s""",
                (guid, num_cara),
            )
            row = cur.fetchone()
    finally:
        conn.close()
    path = _object_path(row[0], MINIO_BUCKET_FACES) if row else None
    if not path:
        raise HTTPException(status_code=404, detail='Cara no encontrada')
    return _stream_object(MINIO_BUCKET_FACES, path)


# ── Frontend UI ───────────────────────────────────────────────────────────────
_FRONTEND = pathlib.Path(__file__).parent / 'frontend'
if _FRONTEND.exists():
    @app.get('/', include_in_schema=False)
    def ui_root():
        return FileResponse(str(_FRONTEND / 'index.html'))
    app.mount('/ui', StaticFiles(directory=str(_FRONTEND), html=True), name='ui')
    # Montado al final: config.js, ejemplos/… (las rutas de la API tienen prioridad)
    app.mount('/', StaticFiles(directory=str(_FRONTEND)), name='frontend')
