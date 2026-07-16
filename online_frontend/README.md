# ThyroidXAgent Clinical Workspace Frontend

```bash
cd /path/to/ThyroidXAgent/online_frontend
npm install
npm run dev -- --port 5174
```

The development server proxies same-origin `/api` requests to `http://127.0.0.1:8788`. Override the server-side target with `VITE_THYRG_PROXY_TARGET` when necessary.

The backend is `thyrgagent.online_adapter:app`.
