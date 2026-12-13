import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import {
  fetchCheckpointFromGitLfs,
  parseGitLfsPointer,
} from '../scripts/fetch-vercel-checkpoint.mjs';

test('parses valid Git LFS pointer metadata', () => {
  const content = [
    'version https://git-lfs.github.com/spec/v1',
    `oid sha256:${'a'.repeat(64)}`,
    'size 510332579',
    '',
  ].join('\n');

  assert.deepEqual(parseGitLfsPointer(Buffer.from(content)), {
    oid: 'a'.repeat(64),
    size: 510332579,
  });
});

test('downloads and verifies a checkpoint through the Git LFS batch API', async () => {
  const directory = await mkdtemp(path.join(os.tmpdir(), 'vercel-lfs-test-'));
  const checkpointPath = path.join(directory, 'checkpoint.pt');
  const contents = Buffer.from('model-weights');
  const oid = createHash('sha256').update(contents).digest('hex');
  await writeFile(checkpointPath, [
    'version https://git-lfs.github.com/spec/v1',
    `oid sha256:${oid}`,
    `size ${contents.length}`,
    '',
  ].join('\n'));

  const requests = [];
  const fetchImpl = async (url, options = {}) => {
    requests.push({ url: String(url), options });
    if (String(url).endsWith('/objects/batch')) {
      return new Response(JSON.stringify({
        objects: [{
          oid,
          size: contents.length,
          actions: {
            download: {
              href: 'https://objects.example/checkpoint',
              header: { Authorization: 'Bearer signed-download' },
            },
          },
        }],
      }), { status: 200 });
    }
    return new Response(contents, { status: 200 });
  };

  try {
    const result = await fetchCheckpointFromGitLfs({
      checkpointPath,
      token: 'test-token',
      branch: 'vercel-hobby-preview-20261213',
      fetchImpl,
      minCheckpointBytes: 1,
    });

    assert.deepEqual(result, { downloaded: true, size: contents.length });
    assert.deepEqual(await readFile(checkpointPath), contents);
    assert.match(requests[0].options.headers.Authorization, /^Basic /);
    assert.equal(requests[1].options.headers.Authorization, 'Bearer signed-download');
    assert.ok(!JSON.stringify(requests[1].options).includes('test-token'));
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

test('rejects a checkpoint download with the wrong SHA-256', async () => {
  const directory = await mkdtemp(path.join(os.tmpdir(), 'vercel-lfs-test-'));
  const checkpointPath = path.join(directory, 'checkpoint.pt');
  const contents = Buffer.from('wrong weights');
  await writeFile(checkpointPath, [
    'version https://git-lfs.github.com/spec/v1',
    `oid sha256:${'b'.repeat(64)}`,
    `size ${contents.length}`,
    '',
  ].join('\n'));

  const fetchImpl = async url => String(url).endsWith('/objects/batch')
    ? new Response(JSON.stringify({
      objects: [{
        oid: 'b'.repeat(64),
        size: contents.length,
        actions: { download: { href: 'https://objects.example/checkpoint' } },
      }],
    }), { status: 200 })
    : new Response(contents, { status: 200 });

  try {
    await assert.rejects(
      fetchCheckpointFromGitLfs({
        checkpointPath,
        token: 'test-token',
        branch: 'vercel-hobby-preview-20261213',
        fetchImpl,
        minCheckpointBytes: 1,
      }),
      /failed size or SHA-256 verification/
    );
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});
