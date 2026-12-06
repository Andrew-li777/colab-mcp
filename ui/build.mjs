import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import esbuild from 'esbuild';

const __dirname = dirname(fileURLToPath(import.meta.url));
const entryFile = resolve(__dirname, 'src/main.ts');
const cssFile = resolve(__dirname, 'src/styles.css');
const outFile = resolve(__dirname, '../src/colab_mcp/ui/panel.html');

const MAX_BYTES = 10 * 1024 * 1024;

const result = await esbuild.build({
  entryPoints: [entryFile],
  bundle: true,
  minify: true,
  write: false,
  format: 'iife',
  platform: 'browser',
  target: 'es2022',
});

if (!result.outputFiles || result.outputFiles.length === 0) {
  throw new Error('esbuild produced no output files');
}

const jsBundle = result.outputFiles[0].text.replaceAll('</script', '<\\/script');
const cssContent = (await readFile(cssFile, 'utf8')).replaceAll('</style', '<\\/style');

const html = `<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Google Colab 控制台</title>
  <style>${cssContent}</style>
</head>
<body>
  <div id="root" class="app-shell"></div>
  <script>${jsBundle}</script>
</body>
</html>
`;

const sizeBytes = Buffer.byteLength(html, 'utf8');
if (sizeBytes > MAX_BYTES) {
  throw new Error(`Bundled HTML exceeds 10 MiB limit (${sizeBytes} bytes)`);
}

await mkdir(dirname(outFile), { recursive: true });
await writeFile(outFile, html, 'utf8');
console.log(`Built ${outFile} (${(sizeBytes / 1024).toFixed(1)} KiB)`);
