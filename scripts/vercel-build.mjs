import { spawnSync } from 'node:child_process';
import { fetchProductionCheckpoint } from './fetch-vercel-checkpoint.mjs';

await fetchProductionCheckpoint();

const build = spawnSync('npm run build', {
  shell: true,
  stdio: 'inherit',
  env: Object.fromEntries(
    Object.entries(process.env).filter(([name]) => name !== 'GITHUB_LFS_TOKEN')
  ),
});

if (build.error) throw build.error;
if (build.status !== 0) process.exit(build.status ?? 1);
