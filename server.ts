import 'dotenv/config';
import express from 'express';
import path from 'node:path';
import fs from 'node:fs';
import { createServer as createViteServer } from 'vite';
import foundryRoutes from './server/routes/foundryRoutes';
import { getStore } from './server/store';

async function startServer() {
  // Initialize persistent store eagerly at boot
  getStore();

  const app = express();
  app.set('trust proxy', 1);
  app.use(express.json({ limit: '5mb' }));
  app.use(
    '/api/training/jobs/:id/checkpoint/upload/:uploadId/chunk/:index',
    express.raw({ type: 'application/octet-stream', limit: '16mb' })
  );
  app.use(
    '/api/training/jobs/:id/checkpoint/upload',
    express.raw({ type: 'application/octet-stream', limit: '600mb' })
  );

  // Mount Foundry Control Plane & Medical Engine APIs
  app.use('/api', foundryRoutes);

  const PORT = Number(process.env.PORT ?? 3000);
  const isProd = process.env.NODE_ENV === 'production';

  if (!isProd) {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(process.cwd(), 'dist');
    if (fs.existsSync(distDir)) {
      app.use(express.static(distDir));
      app.get('*', (_req, res) => {
        res.sendFile(path.join(distDir, 'index.html'));
      });
    }
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`MEDICO AI Foundry control plane listening on http://localhost:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start MEDICO AI Foundry server:', err);
  process.exit(1);
});
