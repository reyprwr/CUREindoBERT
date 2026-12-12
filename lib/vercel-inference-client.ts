import { AnalysisError } from './stunting-pipeline';
import type { IndoBertRecordPrediction } from './stunting-pipeline';

const BATCH_SIZE = 32;
const MAX_NOTE_LENGTH = 4000;

export async function predictOnVercel(
  notes: string[],
  signal: AbortSignal,
  onProgress: (completed: number, total: number) => void
): Promise<IndoBertRecordPrediction[]> {
  if (notes.some(note => note.length > MAX_NOTE_LENGTH)) {
    throw new AnalysisError(`Setiap catatan yang dikirim ke IndoBERT dibatasi ${MAX_NOTE_LENGTH} karakter. Periksa dan ringkas catatan terlebih dahulu.`);
  }
  if (!notes.length) return [];

  const predictions: IndoBertRecordPrediction[] = [];
  const totalBatches = Math.ceil(notes.length / BATCH_SIZE);
  for (let start = 0; start < notes.length; start += BATCH_SIZE) {
    if (signal.aborted) throw new AnalysisError('Analisis dibatalkan.');

    let response: Response;
    try {
      response = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ notes: notes.slice(start, start + BATCH_SIZE) }),
        signal,
      });
    } catch {
      throw new AnalysisError(signal.aborted
        ? 'Analisis dibatalkan.'
        : 'Tidak dapat menghubungi layanan IndoBERT di Vercel.');
    }

    const body: unknown = await response.json().catch(() => null);
    if (!response.ok || !body || typeof body !== 'object') {
      const error = body && typeof body === 'object' && 'error' in body && typeof body.error === 'string'
        ? body.error
        : `Layanan IndoBERT mengembalikan galat (HTTP ${response.status}).`;
      throw new AnalysisError(error);
    }

    const batchPredictions = 'predictions' in body ? body.predictions : null;
    const batch = notes.slice(start, start + BATCH_SIZE);
    if (!Array.isArray(batchPredictions) || batchPredictions.length !== batch.length) {
      throw new AnalysisError('Respons Vercel tidak cocok dengan jumlah catatan yang dikirim.');
    }
    for (const item of batchPredictions) {
      if (!item || typeof item !== 'object') {
        throw new AnalysisError('Respons Vercel memiliki format prediksi yang tidak valid.');
      }
      const prediction = item as Record<string, unknown>;
      if (typeof prediction.label_description !== 'string' || typeof prediction.confidence !== 'number') {
        throw new AnalysisError('Respons Vercel tidak berisi label dan confidence yang valid.');
      }
      predictions.push({
        label_description: prediction.label_description,
        confidence: prediction.confidence,
      });
    }
    onProgress(Math.floor(start / BATCH_SIZE) + 1, totalBatches);
  }

  return predictions;
}
