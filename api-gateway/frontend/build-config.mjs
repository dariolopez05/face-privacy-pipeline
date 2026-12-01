// Build de Vercel: genera config.js con la URL pública de la API.
// Variable de entorno en Vercel: API_BASE=https://api-x-x-x-x.sslip.io
import { writeFileSync } from 'node:fs';

const apiBase = (process.env.API_BASE || '').trim().replace(/\/$/, '');
if (!apiBase) {
  console.error('Falta la variable de entorno API_BASE (URL pública de la API).');
  process.exit(1);
}

writeFileSync('config.js', `window.API_BASE = ${JSON.stringify(apiBase)};\n`);
console.log(`config.js generado → API_BASE=${apiBase}`);
