#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────
# Despliegue del backend en un VPS Ubuntu/Debian.
#
#   git clone https://github.com/dariolopez05/face-privacy-pipeline.git
#   cd face-privacy-pipeline
#   # copia el modelo: age-detection/model/age_classifier.keras
#   bash deploy/setup.sh https://<tu-proyecto>.vercel.app
#
# Se puede volver a ejecutar para actualizar tras un `git pull`.
# ─────────────────────────────────────────────────────────────
set -euo pipefail

cd "$(dirname "$0")/.."

FRONTEND_ORIGIN="${1:-}"
MODEL="age-detection/model/age_classifier.keras"

log()  { printf '\033[1;34m[setup]\033[0m %s\n' "$*"; }
fail() { printf '\033[1;31m[error]\033[0m %s\n' "$*" >&2; exit 1; }

SUDO=""
[ "$(id -u)" -ne 0 ] && SUDO="sudo"

# 1. Docker
if ! command -v docker >/dev/null 2>&1; then
  log "Instalando Docker..."
  curl -fsSL https://get.docker.com | $SUDO sh
  $SUDO usermod -aG docker "$USER" || true
fi
DOCKER="docker"
docker info >/dev/null 2>&1 || DOCKER="$SUDO docker"

# 2. Modelo de edad (no está en git)
[ -f "$MODEL" ] || fail "Falta $MODEL. Cópialo desde tu PC, por ejemplo:
  scp age-detection/model/age_classifier.keras <usuario>@<ip>:~/face-privacy-pipeline/age-detection/model/"

# 3. Swap: compilar las imágenes (TensorFlow, PyTorch) y ejecutar todo necesita memoria
MEM_MB=$(awk '/MemTotal/ {print int($2/1024)}' /proc/meminfo)
if [ "$MEM_MB" -lt 7000 ] && ! swapon --show | grep -q .; then
  log "RAM de ${MEM_MB} MB: creando 4 GB de swap..."
  $SUDO fallocate -l 4G /swapfile
  $SUDO chmod 600 /swapfile
  $SUDO mkswap /swapfile >/dev/null
  $SUDO swapon /swapfile
  grep -q '/swapfile' /etc/fstab || echo '/swapfile none swap sw 0 0' | $SUDO tee -a /etc/fstab >/dev/null
fi

# 4. Firewall: abrir 80/443
if command -v ufw >/dev/null 2>&1 && $SUDO ufw status | grep -q active; then
  $SUDO ufw allow 80/tcp && $SUDO ufw allow 443/tcp
fi
# Oracle Cloud trae reglas iptables que bloquean todo salvo SSH
if $SUDO iptables -L INPUT -n 2>/dev/null | grep -q 'REJECT'; then
  log "Abriendo 80/443 en iptables..."
  $SUDO iptables -I INPUT 6 -m state --state NEW -p tcp --dport 80 -j ACCEPT
  $SUDO iptables -I INPUT 6 -m state --state NEW -p tcp --dport 443 -j ACCEPT
  command -v netfilter-persistent >/dev/null 2>&1 && $SUDO netfilter-persistent save || true
fi

# 5. .env con contraseñas aleatorias (solo la primera vez)
if [ ! -f .env ]; then
  [ -n "$FRONTEND_ORIGIN" ] || fail "Primera ejecución: pasa la URL de Vercel como argumento.
  bash deploy/setup.sh https://<tu-proyecto>.vercel.app"
  IP=$(curl -4 -fsS https://ifconfig.me || curl -4 -fsS https://api.ipify.org)
  [ -n "$IP" ] || fail "No se pudo obtener la IP pública"
  API_DOMAIN="api-${IP//./-}.sslip.io"
  rnd() { tr -dc 'A-Za-z0-9' </dev/urandom | head -c 24; }
  log "Generando .env (API_DOMAIN=$API_DOMAIN)"
  cat > .env <<EOF
POSTGRES_DB=facedb
POSTGRES_USER=faceuser
POSTGRES_PASSWORD=$(rnd)
MINIO_ROOT_USER=minio$(rnd | head -c 6)
MINIO_ROOT_PASSWORD=$(rnd)
API_DOMAIN=$API_DOMAIN
ALLOWED_ORIGINS=${FRONTEND_ORIGIN%/}
RATE_LIMIT_PER_MIN=6
RETENTION_MINUTES=60
EOF
  chmod 600 .env
elif [ -n "$FRONTEND_ORIGIN" ]; then
  sed -i "s|^ALLOWED_ORIGINS=.*|ALLOWED_ORIGINS=${FRONTEND_ORIGIN%/}|" .env
fi

# 6. Levantar todo
log "Construyendo y arrancando contenedores (la primera vez tarda 10-20 min)..."
$DOCKER compose -f docker-compose.yml -f docker-compose.prod.yml up -d --build --remove-orphans

API_DOMAIN=$(grep '^API_DOMAIN=' .env | cut -d= -f2)
log "Esperando a la API en https://$API_DOMAIN/health ..."
for _ in $(seq 1 60); do
  if curl -fsS "https://$API_DOMAIN/health" >/dev/null 2>&1; then
    log "Listo ✔  API pública: https://$API_DOMAIN"
    log "En Vercel define la variable API_BASE=https://$API_DOMAIN"
    exit 0
  fi
  sleep 5
done
fail "La API no responde todavía. Revisa: $DOCKER compose -f docker-compose.yml -f docker-compose.prod.yml logs caddy api-gateway"
