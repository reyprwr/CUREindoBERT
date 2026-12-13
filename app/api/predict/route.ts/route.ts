import { NextResponse } from 'next/server';

export const runtime = 'nodejs';
export const maxDuration = 300;

const MAX_BODY_BYTES = 1024 * 1024;
const MAX_NOTES = 32;
const MAX_NOTE_LENGTH = 4000;
const REQUEST_TIMEOUT_MS = 240_000;

type Prediction = {
  label_description: string;
  confidence: number;
};

function jsonError(error: string, status: number): NextResponse {
  return NextResponse.json({ error }, {
    status,
    headers: { 'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff' },
  });
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function getSpaceUrl(): string {
  const space = process.env.NEXT_PUBLIC_ZEROGPU_SPACE?.trim();
  if (!space) throw new Error('NEXT_PUBLIC_ZEROGPU_SPACE is not configured.');

  if (/^[\w.-]+\/[\w.-]+$/.test(space)) {
    const [owner, name] = space.split('/');
    return `https://${owner}-${name}.hf.space`;
  }

  let url: URL;
  try {
    url = new URL(space);
  } catch {
    throw new Error('NEXT_PUBLIC_ZEROGPU_SPACE must be a Space ID or HTTPS URL.');
  }
  if (url.protocol !== 'https:' || !url.hostname.endsWith('.hf.space')) {
    throw new Error('NEXT_PUBLIC_ZEROGPU_SPACE must point to a Hugging Face Space.');
  }
  return url.origin;
}

function getCompletedOutput(eventStream: string): unknown {
  for (const block of eventStream.split(/\r?\n\r?\n/)) {
    const lines = block.split(/\r?\n/);
    const event = lines.find(line => line.startsWith('event:'))?.slice(6).trim();
    const data = lines
      .filter(line => line.startsWith('data:'))
      .map(line => line.slice(5).trim())
      .join('\n');

    if (event === 'error') throw new Error('The Hugging Face Space reported an inference error.');
    if (event === 'complete' && data) return JSON.parse(data) as unknown;
  }
  throw new Error('The Hugging Face Space did not return a completed prediction.');
}

function validatePredictions(output: unknown, expectedCount: number): Prediction[] {
  const predictions = Array.isArray(output) && output.length === 1 ? output[0] : null;
  if (!Array.isArray(predictions) || predictions.length !== expectedCount) {
    throw new Error('The Hugging Face Space returned a mismatched prediction count.');
  }

  return predictions.map((item): Prediction => {
    if (
      !isRecord(item) ||
      typeof item.label_description !== 'string' ||
      typeof item.confidence !== 'number'
    ) {
      throw new Error('The Hugging Face Space returned an invalid prediction.');
    }
    return {
      label_description: item.label_description,
      confidence: item.confidence,
    };
  });
}

export async function POST(request: Request): Promise<NextResponse> {
  const contentLength = Number(request.headers.get('content-length') ?? '0');
  if (contentLength > MAX_BODY_BYTES) {
    return jsonError('Request body must not exceed 1 MiB.', 413);
  }

  let rawBody: string;
  try {
    rawBody = await request.text();
  } catch {
    return jsonError('Could not read the request body.', 400);
  }
  if (new TextEncoder().encode(rawBody).byteLength > MAX_BODY_BYTES) {
    return jsonError('Request body must not exceed 1 MiB.', 413);
  }

  let payload: unknown;
  try {
    payload = JSON.parse(rawBody) as unknown;
  } catch {
    return jsonError('Request body must contain valid JSON.', 400);
  }

  const notes = isRecord(payload) ? payload.notes : null;
  if (!Array.isArray(notes) || notes.length < 1 || notes.length > MAX_NOTES) {
    return jsonError(`Provide between 1 and ${MAX_NOTES} notes.`, 400);
  }
  if (notes.some(note => typeof note !== 'string' || note.length > MAX_NOTE_LENGTH)) {
    return jsonError(`Each note must be text no longer than ${MAX_NOTE_LENGTH} characters.`, 400);
  }

  let spaceUrl: string;
  try {
    spaceUrl = getSpaceUrl();
  } catch (error) {
    return jsonError(error instanceof Error ? error.message : 'Hugging Face Space is not configured.', 500);
  }

  const signal = AbortSignal.timeout(REQUEST_TIMEOUT_MS);
  try {
    const submitResponse = await fetch(`${spaceUrl}/gradio_api/call/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ data: [notes] }),
      signal,
    });
    if (!submitResponse.ok) {
      return jsonError(`Hugging Face Space rejected the request (HTTP ${submitResponse.status}).`, 502);
    }

    const submission: unknown = await submitResponse.json();
    const eventId = isRecord(submission) ? submission.event_id : null;
    if (typeof eventId !== 'string' || !/^[\w-]+$/.test(eventId)) {
      return jsonError('Hugging Face Space returned an invalid job ID.', 502);
    }

    const resultResponse = await fetch(
      `${spaceUrl}/gradio_api/call/predict/${encodeURIComponent(eventId)}`,
      { headers: { Accept: 'text/event-stream' }, signal },
    );
    if (!resultResponse.ok) {
      return jsonError(`Hugging Face Space failed to return predictions (HTTP ${resultResponse.status}).`, 502);
    }

    const eventStream = await resultResponse.text();
    const output = getCompletedOutput(eventStream);
    const predictions = validatePredictions(output, notes.length);
    return NextResponse.json(
      { predictions },
      { headers: { 'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff' } },
    );
  } catch (error) {
    if (error instanceof Error && error.name === 'TimeoutError') {
      return jsonError('Hugging Face ZeroGPU inference timed out. Please try again.', 504);
    }
    return jsonError(
      error instanceof Error ? error.message : 'Could not complete Hugging Face ZeroGPU inference.',
      502,
    );
  }
}
