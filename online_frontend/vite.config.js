import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      '/api': {
        target: process.env.VITE_THYRG_PROXY_TARGET || 'http://127.0.0.1:8788',
        changeOrigin: true,
      },
    },
  },
});
