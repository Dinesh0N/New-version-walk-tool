import express from 'express';
import { createServer as createViteServer } from 'vite';
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
import { fileURLToPath } from 'node:url';

const execFileAsync = promisify(execFile);
const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT_DIR = __dirname;
const ADDON_DIR = path.join(ROOT_DIR, 'footwork_walk');
const ZIP_PATH = path.join(ROOT_DIR, 'footwork_walk-2.1.0.zip');

interface AddonFileEntry {
  path: string;
  sizeBytes: number;
  category: 'core' | 'rigging' | 'native' | 'manifest';
}

function parseManifest(tomlText: string): Record<string, string> {
  const result: Record<string, string> = {};
  for (const rawLine of tomlText.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line || line.startsWith('#') || line.startsWith('[')) continue;
    const match = line.match(/^([a-zA-Z0-9_]+)\s*=\s*"([^"]*)"/);
    if (match) {
      result[match[1]] = match[2];
    }
  }
  return result;
}

function collectAddonFiles(baseDir: string, currentDir = baseDir): AddonFileEntry[] {
  const entries: AddonFileEntry[] = [];
  if (!fs.existsSync(currentDir)) return entries;

  for (const item of fs.readdirSync(currentDir, { withFileTypes: true })) {
    if (item.name === '__pycache__' || item.name.startsWith('.')) continue;
    const fullPath = path.join(currentDir, item.name);
    if (item.isDirectory()) {
      entries.push(...collectAddonFiles(baseDir, fullPath));
    } else if (item.isFile()) {
      const ext = path.extname(item.name);
      if (ext === '.pyc' || ext === '.pyo' || ext === '.zip') continue;
      const rel = path.relative(baseDir, fullPath).replace(/\\/g, '/');
      const stat = fs.statSync(fullPath);
      let category: AddonFileEntry['category'] = 'core';
      if (rel.startsWith('bin/')) category = 'native';
      else if (rel.endsWith('.toml')) category = 'manifest';
      else if (
        rel.includes('rig') ||
        rel.includes('library') ||
        rel.includes('crowd') ||
        rel.includes('gait')
      ) {
        category = 'rigging';
      }
      entries.push({ path: rel, sizeBytes: stat.size, category });
    }
  }
  return entries.sort((a, b) => a.path.localeCompare(b.path));
}

function getZipMetadata() {
  if (!fs.existsSync(ZIP_PATH)) {
    return { available: false, filename: 'footwork_walk-2.1.0.zip', sizeBytes: 0, sha256: '' };
  }
  const buf = fs.readFileSync(ZIP_PATH);
  const sha256 = crypto.createHash('sha256').update(buf).digest('hex');
  return {
    available: true,
    filename: 'footwork_walk-2.1.0.zip',
    sizeBytes: buf.length,
    sha256,
  };
}

async function startServer() {
  const app = express();
  app.use(express.json());

  app.get('/api/health', (_req, res) => {
    res.json({ ok: true, version: '2.1.0' });
  });

  app.get('/api/addon/overview', (_req, res) => {
    try {
      const manifestPath = path.join(ADDON_DIR, 'blender_manifest.toml');
      const manifestText = fs.existsSync(manifestPath)
        ? fs.readFileSync(manifestPath, 'utf-8')
        : '';
      const manifest = parseManifest(manifestText);
      const files = collectAddonFiles(ADDON_DIR);
      const totalSourceBytes = files.reduce((acc, f) => acc + f.sizeBytes, 0);
      const zip = getZipMetadata();

      res.json({
        manifest: {
          id: manifest.id || 'footwork_walk',
          version: manifest.version || '2.1.0',
          name: manifest.name || 'FootWork Walk Path',
          tagline: manifest.tagline || 'Walk characters and creatures along curves with zero foot slide',
          blenderVersionMin: manifest.blender_version_min || '5.0.0',
          license: 'GPL-3.0-or-later',
        },
        zip,
        fileCount: files.length,
        totalSourceBytes,
        files,
      });
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Failed to inspect addon package' });
    }
  });

  app.get('/api/download/footwork_walk-2.1.0.zip', (_req, res) => {
    if (!fs.existsSync(ZIP_PATH)) {
      res.status(404).json({ error: 'Package archive footwork_walk-2.1.0.zip not found.' });
      return;
    }
    res.download(ZIP_PATH, 'footwork_walk-2.1.0.zip');
  });

  app.post('/api/tests/run', async (_req, res) => {
    const startMs = Date.now();
    try {
      const { stdout, stderr } = await execFileAsync(
        'python3',
        [path.join(ROOT_DIR, 'tests', 'test_unit_offline.py')],
        { cwd: ROOT_DIR, timeout: 15000 }
      );
      const combined = `${stdout}\n${stderr}`.trim();
      const tests: Array<{ name: string; suite: string; passed: boolean }> = [];
      for (const line of combined.split(/\r?\n/)) {
        const m = line.match(/^([a-zA-Z0-9_]+)\s+\(__main__\.([a-zA-Z0-9_]+)\.[^)]+\)\s+\.\.\.\s+(ok|FAIL|ERROR|skipped)/);
        if (m) {
          tests.push({
            name: m[1],
            suite: m[2],
            passed: m[3] === 'ok',
          });
        }
      }
      const durationMs = Date.now() - startMs;
      res.json({
        ok: tests.length > 0 && tests.every((t) => t.passed),
        durationMs,
        passedCount: tests.filter((t) => t.passed).length,
        totalCount: tests.length,
        tests,
      });
    } catch (err: unknown) {
      const durationMs = Date.now() - startMs;
      const errObj = err as { stdout?: string; stderr?: string; message?: string };
      res.status(500).json({
        ok: false,
        durationMs,
        passedCount: 0,
        totalCount: 0,
        tests: [],
        error: errObj.stderr || errObj.message || 'Verification suite failed',
      });
    }
  });

  if (process.env.NODE_ENV !== 'production') {
    const vite = await createViteServer({
      server: { middlewareMode: true, hmr: false },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.join(ROOT_DIR, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  const PORT = 3000;
  app.listen(PORT, '0.0.0.0', () => {
    console.log(`FootWork Walk Path Studio listening on http://0.0.0.0:${PORT}`);
  });
}

startServer();
