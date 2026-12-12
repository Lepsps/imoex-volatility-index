import {build} from 'esbuild';
import {copyFile, readFile} from 'node:fs/promises';

const styles = await Promise.all(
  ['ui/.generated/briefing.css', 'ui/overview.css'].map((path) => readFile(path, 'utf8')),
);

await build({
  entryPoints: ['ui/component.tsx'],
  outfile: 'ui/dist/component.js',
  bundle: true,
  format: 'esm',
  minify: true,
  legalComments: 'eof',
  target: ['es2022'],
  loader: {'.woff2': 'dataurl', '.woff': 'dataurl', '.ttf': 'dataurl'},
  define: {'process.env.NODE_ENV': '"production"'},
  footer: {css: styles.join('\n')},
});

await Promise.all([
  copyFile('ui/index.html', 'ui/dist/index.html'),
  copyFile('static/imoex-titanium.webp', 'ui/dist/imoex-titanium.webp'),
  copyFile('static/adwaita-sans.woff2', 'ui/dist/adwaita-sans.woff2'),
  copyFile('static/adwaita-sans-license.txt', 'ui/dist/adwaita-sans-license.txt'),
]);
