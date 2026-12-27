import { GoogleGenAI } from '@google/genai';

const DEFAULT_MODEL = 'gemini-helium';

export function isGeminiConfigured(): boolean {
  const key = process.env.GEMINI_API_KEY;
  return Boolean(key && key.trim().length > 10 && !key.includes('MY_GEMINI_API_KEY'));
}

let cachedClient: GoogleGenAI | null = null;
let cachedKey = '';

function getClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY?.trim() ?? '';
  if (!isGeminiConfigured()) {
    throw new GeminiConfigError(
      'GEMINI_API_KEY is not configured. Configure it in Settings > Secrets to execute live AI orchestration and clinical language agents.'
    );
  }
  if (!cachedClient || cachedKey !== apiKey) {
    cachedClient = new GoogleGenAI({
      apiKey,
      httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
    });
    cachedKey = apiKey;
  }
  return cachedClient;
}

export class GeminiConfigError extends Error {
  status = 503;
  constructor(message: string) {
    super(message);
    this.name = 'GeminiConfigError';
  }
}

export async function runGeminiText(params: {
  model?: string;
  systemInstruction: string;
  input: string;
  thinkingLevel?: 'minimal' | 'low' | 'medium' | 'high';
}): Promise<{ text: string; modelUsed: string; latencyMs: number }> {
  const ai = getClient();
  const model = params.model || DEFAULT_MODEL;
  const started = Date.now();

  const interaction = await ai.interactions.create({
    model,
    input: params.input,
    system_instruction: params.systemInstruction,
    ...(params.thinkingLevel ? { generation_config: { thinking_level: params.thinkingLevel } } : {}),
    store: false,
  });

  const text = interaction.output_text?.trim() ?? '';
  if (!text) {
    throw new Error('Model returned an empty text output.');
  }

  return {
    text,
    modelUsed: model,
    latencyMs: Date.now() - started,
  };
}

export async function runGeminiJson<T = unknown>(params: {
  model?: string;
  systemInstruction: string;
  input: string;
  schema: Record<string, unknown>;
  thinkingLevel?: 'minimal' | 'low' | 'medium' | 'high';
}): Promise<{ data: T; rawText: string; modelUsed: string; latencyMs: number }> {
  const ai = getClient();
  const model = params.model || DEFAULT_MODEL;
  const started = Date.now();

  const interaction = await ai.interactions.create({
    model,
    input: params.input,
    system_instruction: params.systemInstruction,
    ...(params.thinkingLevel ? { generation_config: { thinking_level: params.thinkingLevel } } : {}),
    response_format: {
      type: 'text',
      mime_type: 'application/json',
      schema: params.schema,
    },
    store: false,
  });

  const rawText = interaction.output_text?.trim() ?? '';
  if (!rawText) {
    throw new Error('Model returned an empty JSON response.');
  }

  const parsed = JSON.parse(rawText) as T;
  return {
    data: parsed,
    rawText,
    modelUsed: model,
    latencyMs: Date.now() - started,
  };
}
