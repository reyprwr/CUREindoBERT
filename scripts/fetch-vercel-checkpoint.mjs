import { createHash } from 'node:crypto';
import { createWriteStream } from 'node:fs';
import { mkdir, readFile, rename, stat, unlink } from 'node:fs/promises';
import path from 'node:path';
import { Readable, Transform } from 'node:stream';
import { pipeline } from 'node:stream/promises';
import { fileURLToPath } from 'node:url';

export const MIN_CHECKPOINT_BYTES = 100_000_000;
const MAX_CHECKPOINT_BYTES = 1_000_000_000;
const REPO_OWNER = 'reyprwr';
const REPO_NAME = 'CUREindoBERT';
const PRODUCTION_BRANCH = 'main';
const POINTER_VERSION = 'version https://git-lfs.github.com/spec/v1';

export function parseGitLfsPointer(
  contents,
  { minCheckpointBytes = MIN_CHECKPOINT_BYTES, maxCheckpointBytes = MAX_CHECKPOINT_BYTES } = {}
) {
  const lines = contents.toString('utf8').trimEnd().split(/\r?\n/);
  if (lines[0] !== POINTER_VERSION) {
    throw new Error('Checkpoint is not a valid Git LFS pointer.');
  }

  const oid = lines.find(line => line.startsWith('oid sha256:'))?.slice('oid sha256:'.length);
  const sizeText = lines.find(line => line.startsWith('size '))?.slice('size '.length);
  const size = Number(sizeText);
  if (!oid || !/^[a-f0-9]{64}$/.test(oid) || !Number.isSafeInteger(size) || size <= 0) {
    throw new Error('Git LFS pointer has invalid checksum or size metadata.');
  }
  if (size < minCheckpointBytes || size > maxCheckpointBytes) {
    throw new Error(`Git LFS checkpoint size ${size} bytes is outside the expected range.`);
  }

  return { oid, size };
}

export async function fetchCheckpointFromGitLfs({
  checkpointPath,
  token,
  owner = REPO_OWNER,
  repo = REPO_NAME,
  branch,
  fetchImpl = fetch,
  minCheckpointBytes = MIN_CHECKPOINT_BYTES,
}) {
  let fileInfo;
  try {
    fileInfo = await stat(checkpointPath);
  } catch (error) {
    if (error.code === 'ENOENT') {
      throw new Error(`Checkpoint pointer is missing at ${checkpointPath}.`);
    }
    throw error;
  }

  if (fileInfo.size >= MIN_CHECKPOINT_BYTES) {
    return { downloaded: false, size: fileInfo.size };
  }
  if (!token) {
    throw new Error('Set GITHUB_LFS_TOKEN in the new Vercel project Production environment variables.');
  }
  if (owner.toLowerCase() !== REPO_OWNER.toLowerCase()
    || repo.toLowerCase() !== REPO_NAME.toLowerCase()
    || branch !== PRODUCTION_BRANCH) {
    throw new Error('Refusing to fetch the checkpoint from an unexpected repository or branch.');
  }

  const { oid, size } = parseGitLfsPointer(await readFile(checkpointPath), {
    minCheckpointBytes,
  });
  const endpoint = `https://github.com/${owner}/${repo}.git/info/lfs/objects/batch`;
  const authorization = `Basic ${Buffer.from(`x-access-token:${token}`).toString('base64')}`;
  const batchResponse = await fetchImpl(endpoint, {
    method: 'POST',
    headers: {
      Accept: 'application/vnd.git-lfs+json',
      Authorization: authorization,
      'Content-Type': 'application/vnd.git-lfs+json',
    },
    body: JSON.stringify({
      operation: 'download',
      transfers: ['basic'],
      ref: { name: `refs/heads/${branch}` },
      objects: [{ oid, size }],
    }),
  });
  if (!batchResponse.ok) {
    throw new Error(`GitHub LFS authorization failed (HTTP ${batchResponse.status}). Check the read-only token and repo access.`);
  }

  const batch = await batchResponse.json();
  const object = batch.objects?.find(item => item.oid === oid && item.size === size);
  if (object?.error) {
    throw new Error(`GitHub LFS could not provide the checkpoint (code ${object.error.code}).`);
  }
  const download = object?.actions?.download;
  if (!download?.href || new URL(download.href).protocol !== 'https:') {
    throw new Error('GitHub LFS returned an invalid checkpoint download action.');
  }

  const response = await fetchImpl(download.href, { headers: download.header ?? {} });
  if (!response.ok || !response.body) {
    throw new Error(`GitHub LFS checkpoint download failed (HTTP ${response.status}).`);
  }

  const temporaryPath = `${checkpointPath}.${process.pid}.download`;
  let downloadedBytes = 0;
  const hash = createHash('sha256');
  const verifyStream = new Transform({
    transform(chunk, encoding, callback) {
      downloadedBytes += chunk.length;
      if (downloadedBytes > size) {
        callback(new Error('Git LFS download exceeded its declared size.'));
        return;
      }
      hash.update(chunk);
      callback(null, chunk);
    },
  });

  try {
    await mkdir(path.dirname(checkpointPath), { recursive: true });
    await pipeline(Readable.fromWeb(response.body), verifyStream, createWriteStream(temporaryPath));
    if (downloadedBytes !== size || hash.digest('hex') !== oid) {
      throw new Error('Git LFS checkpoint failed size or SHA-256 verification.');
    }
    await unlink(checkpointPath);
    await rename(temporaryPath, checkpointPath);
  } catch (error) {
    await unlink(temporaryPath).catch(cleanupError => {
      if (cleanupError.code !== 'ENOENT') throw cleanupError;
    });
    throw error;
  }

  return { downloaded: true, size };
}

export async function fetchProductionCheckpoint() {
  if (process.env.VERCEL_ENV !== 'production') {
    console.log('Skipping Git LFS checkpoint fetch outside Vercel Production.');
    return;
  }

  const owner = process.env.VERCEL_GIT_REPO_OWNER ?? '';
  const repo = process.env.VERCEL_GIT_REPO_SLUG ?? '';
  const branch = process.env.VERCEL_GIT_COMMIT_REF ?? '';
  const checkpointPath = path.resolve(
    path.dirname(fileURLToPath(import.meta.url)),
    '..',
    'checkpoints',
    'indobert_rcnn_stunting_e50_warmstart.pt'
  );
  const result = await fetchCheckpointFromGitLfs({
    checkpointPath,
    token: process.env.GITHUB_LFS_TOKEN,
    owner,
    repo,
    branch,
  });

  console.log(result.downloaded
    ? `Fetched and verified Git LFS checkpoint (${result.size} bytes).`
    : `Git LFS checkpoint is already hydrated (${result.size} bytes).`);
}
