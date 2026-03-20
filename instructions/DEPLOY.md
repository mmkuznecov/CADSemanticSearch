# CADFind — Production Deployment Guide

Full instructions for deploying inside a **Docker container without systemd**, using **Cloudflare Tunnel** for public access.

Stack: `nginx` + `uvicorn` + `cloudflared` managed by `supervisor`

---

## Prerequisites

- Domain managed by Cloudflare (free plan)
- Container with root access
- App already set up (see README.md)
- `uv` environment activated: `source .venv/bin/activate`

---

## Overview

```
Browser
  → Cloudflare edge (HTTPS)
  → cloudflared tunnel (http2, outbound from container)
  → nginx :80
    ├── /         → ui/dist/  (static React files)
    └── /api/     → uvicorn :8000  (FastAPI)
```

No port forwarding needed. The tunnel is an outbound connection so it works behind NAT/Docker.

---

## Step 1 — Install system dependencies

```bash
apt update && apt install -y nginx supervisor

# cloudflared binary
curl -L https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 \
    -o /usr/local/bin/cloudflared
chmod +x /usr/local/bin/cloudflared
cloudflared --version
```

---

## Step 2 — Build the UI

```bash
cd /home/container/shared/CLEAN_CAD/CADSemanticSearch/ui

# empty VITE_API_URL = use relative /api/ path via nginx proxy
echo "VITE_API_URL=" > .env.production

npm install
npm run build
# → files land in ui/dist/

# fix permissions so nginx (www-data) can read the files
chmod -R 755 /home/container/shared/CLEAN_CAD/CADSemanticSearch/ui/dist
chmod 755 /home/container/shared/CLEAN_CAD/CADSemanticSearch/ui
chmod 755 /home/container/shared/CLEAN_CAD/CADSemanticSearch
chmod 755 /home/container/shared/CLEAN_CAD
chmod 755 /home/container/shared
chmod 755 /home/container

cd /home/container/shared/CLEAN_CAD/CADSemanticSearch
```

---

## Step 3 — Configure nginx

```bash
# remove default site
rm -f /etc/nginx/sites-enabled/default

cat > /etc/nginx/sites-available/cadsemanticsearch << 'EOF'
server {
    listen 80;
    server_name cadsemanticsearch.xyz www.cadsemanticsearch.xyz;

    root /home/container/shared/CLEAN_CAD/CADSemanticSearch/ui/dist;
    index index.html;

    # UI — SPA fallback
    location / {
        try_files $uri $uri/ /index.html;
    }

    # static assets — long cache
    location /assets/ {
        expires 1y;
        add_header Cache-Control "public, immutable";
    }

    # API — proxy to uvicorn
    location /api/ {
        proxy_pass         http://127.0.0.1:8000/;
        proxy_set_header   Host $host;
        proxy_set_header   X-Real-IP $remote_addr;
        proxy_set_header   X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header   X-Forwarded-Proto $scheme;
        proxy_read_timeout 300;
        proxy_send_timeout 300;
        client_max_body_size 100M;
    }
}
EOF

# enable it
ln -sf /etc/nginx/sites-available/cadsemanticsearch /etc/nginx/sites-enabled/

# test config
nginx -t
# expected: syntax is ok / test is successful
```

---

## Step 4 — Set up Cloudflare Tunnel

### 4a. Authenticate (one-time)

```bash
cloudflared tunnel login
# prints a URL — open it in browser, select cadsemanticsearch.xyz, click Authorize
```

### 4b. Create tunnel (one-time)

```bash
cloudflared tunnel create cad-search
# prints: Created tunnel cad-search with id XXXXXXXX-XXXX-XXXX-XXXX-XXXXXXXXXXXX
# save that UUID
```

### 4c. Route domain to tunnel (one-time)

> First delete any existing A/AAAA records for `@` and `www` in Cloudflare DNS dashboard,
> then run:

```bash
cloudflared tunnel route dns cad-search cadsemanticsearch.xyz
cloudflared tunnel route dns cad-search www.cadsemanticsearch.xyz
```

### 4d. Write tunnel config

Replace `YOUR-TUNNEL-UUID` with the actual UUID from step 4b:

```bash
# check your UUID
cloudflared tunnel list

export TUNNEL_ID=YOUR-TUNNEL-UUID

cat > ~/.cloudflared/config.yml << EOF
tunnel: ${TUNNEL_ID}
credentials-file: /root/.cloudflared/${TUNNEL_ID}.json
protocol: http2

ingress:
  - hostname: cadsemanticsearch.xyz
    service: http://localhost:80
  - hostname: www.cadsemanticsearch.xyz
    service: http://localhost:80
  - service: http_status:404
EOF

# verify
cat ~/.cloudflared/config.yml
```

> **Important:** `protocol: http2` is required — QUIC/UDP is blocked in this container.

---

## Step 5 — Configure supervisor

```bash
mkdir -p /var/log/cad-search

# get the exact uvicorn path
source /home/container/shared/CLEAN_CAD/CADSemanticSearch/.venv/bin/activate
which uvicorn
# → /home/container/shared/CLEAN_CAD/CADSemanticSearch/.venv/bin/uvicorn

cat > /etc/supervisor/conf.d/cad-search.conf << 'EOF'
[supervisord]
nodaemon=false
logfile=/var/log/cad-search/supervisord.log
pidfile=/var/run/supervisord.pid

[unix_http_server]
file=/var/run/supervisor.sock

[rpcinterface:supervisor]
supervisor.rpcinterface_factory = supervisor.rpcinterface:make_main_rpcinterface

[supervisorctl]
serverurl=unix:///var/run/supervisor.sock

[program:nginx]
command=/usr/sbin/nginx -g "daemon off;"
autostart=true
autorestart=true
stdout_logfile=/var/log/cad-search/nginx.log
stderr_logfile=/var/log/cad-search/nginx-err.log

[program:cad-api]
command=/home/container/shared/CLEAN_CAD/CADSemanticSearch/.venv/bin/uvicorn api.main:app --host 127.0.0.1 --port 8000
directory=/home/container/shared/CLEAN_CAD/CADSemanticSearch
environment=PROCESSED_DIR="data/processed",INDEX_DIR="data/index",DB_PATH="data/catalogue.db"
autostart=true
autorestart=true
stdout_logfile=/var/log/cad-search/api.log
stderr_logfile=/var/log/cad-search/api-err.log

[program:cloudflared]
command=/usr/local/bin/cloudflared tunnel --protocol http2 --config /root/.cloudflared/config.yml run cad-search
autostart=true
autorestart=true
stdout_logfile=/var/log/cad-search/cloudflared.log
stderr_logfile=/var/log/cad-search/cloudflared-err.log
EOF
```

---

## Step 6 — Start everything

```bash
# make sure nothing else is holding port 80
kill $(lsof -t -i:80) 2>/dev/null || true
kill $(lsof -t -i:8000) 2>/dev/null || true

# launch all three via supervisor
supervisord -c /etc/supervisor/conf.d/cad-search.conf

# check status
supervisorctl status
```

Expected output:
```
cad-api       RUNNING   pid XXXXX, uptime 0:00:05
cloudflared   RUNNING   pid XXXXX, uptime 0:00:05
nginx         RUNNING   pid XXXXX, uptime 0:00:05
```

---

## Step 7 — Verify

```bash
# 1. API responds directly
curl http://127.0.0.1:8000/health

# 2. nginx proxies API correctly
curl http://localhost/api/health

# 3. nginx serves UI
curl -s http://localhost/ | head -3
# should return <!DOCTYPE html>...

# 4. tunnel is connected
supervisorctl tail cloudflared stderr
# look for: Registered tunnel connection ... protocol=http2
```

Then open **https://cadsemanticsearch.xyz** in your browser.

---

## On container restart

Nothing auto-starts without systemd. Run this every time the container boots:

```bash
# kill any stale processes first
kill $(lsof -t -i:80) 2>/dev/null || true
kill $(lsof -t -i:8000) 2>/dev/null || true

# start everything
supervisord -c /etc/supervisor/conf.d/cad-search.conf
```

---

## Day-to-day commands

```bash
# status of all services
supervisorctl status

# restart one service
supervisorctl restart cad-api
supervisorctl restart nginx
supervisorctl restart cloudflared

# live logs
supervisorctl tail -f cad-api stderr
supervisorctl tail -f cloudflared stderr
supervisorctl tail -f nginx stderr

# stop everything
supervisorctl stop all

# reload nginx config after changes (no restart needed)
supervisorctl signal HUP nginx

# rebuild UI after frontend changes
cd ui && npm run build && cd ..
chmod -R 755 ui/dist
supervisorctl signal HUP nginx
```

---

## Troubleshooting

### 500 Internal Server Error from nginx
**Cause:** nginx cannot read the `ui/dist` files (permission denied).
```bash
tail -5 /var/log/nginx/error.log
# look for: Permission denied

# fix
chmod -R 755 /home/container/shared/CLEAN_CAD/CADSemanticSearch/ui/dist
chmod 755 /home/container
chmod 755 /home/container/shared
chmod 755 /home/container/shared/CLEAN_CAD
chmod 755 /home/container/shared/CLEAN_CAD/CADSemanticSearch
supervisorctl restart nginx
```

### 502 Bad Gateway from Cloudflare
**Cause:** Cloudflare reaches the tunnel but nginx returns an error.
```bash
curl -H "Host: cadsemanticsearch.xyz" http://localhost/
tail -5 /var/log/nginx/error.log
```

### Error 1033 — Cloudflare Tunnel error
**Cause:** Tunnel is not connected.
```bash
supervisorctl tail cloudflared stderr
supervisorctl restart cloudflared
```

### Tunnel keeps using QUIC and timing out
**Cause:** `protocol: http2` not being applied.
```bash
# force it in both the config file AND the supervisor command
grep protocol ~/.cloudflared/config.yml
grep cloudflared /etc/supervisor/conf.d/cad-search.conf
# both must reference http2

supervisorctl restart cloudflared
```

### Port 80 already in use
**Cause:** A stale nginx process from before supervisor.
```bash
kill $(lsof -t -i:80)
supervisorctl restart nginx
```

### `supervisord: command not found`
```bash
apt install -y supervisor
```

### API not found in index
Check the index was actually built:
```bash
curl http://127.0.0.1:8000/health
# indices should show n_vectors > 0
# if empty: python scripts/build_index.py
```