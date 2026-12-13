import { spawnSync } from 'node:child_process';
import { fetchProductionCheckpoint } from './fetch-vercel-checkpoint.mjs';

if (process.env.NEXT_PUBLIC_VERCEL_INFERENCE === 'true') {
  await fetchProductionCheckpoint();
} else {
  console.log('Skipping Vercel checkpoint fetch; using Hugging Face ZeroGPU.');
}

const build = spawnSync('npm run build', {
  shell: true,
  stdio: 'inherit',
  env: Object.fromEntries(
    Object.entries(process.env).filter(([name]) => name !== 'GITHUB_LFS_TOKEN')
  ),
});

if (build.error) throw build.error;
if (build.status !== 0) process.exit(build.status ?? 1);
