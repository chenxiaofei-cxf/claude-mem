/**
 * OpenAICompatibleAgent: OpenAI-compatible API observation extraction
 *
 * Supports any service implementing the /v1/chat/completions API:
 * OpenAI, DeepSeek, Ollama, Azure OpenAI, DashScope (Bailian), etc.
 *
 * Responsibility:
 * - Call any OpenAI-compatible REST API for observation extraction
 * - Parse XML responses (same format as Claude/Gemini/OpenRouter)
 * - Sync to database and Chroma
 * - Support configurable base URL, model, and optional API key
 */

import { SettingsDefaultsManager } from '../../shared/SettingsDefaultsManager.js';
import { USER_SETTINGS_PATH } from '../../shared/paths.js';
import {
  estimateTokens,
  truncateConversationHistory
} from '../../utils/error-messages.js';
import { logger } from '../../utils/logger.js';
import type { ConversationMessage } from '../worker-types.js';
import { DatabaseManager } from './DatabaseManager.js';
import { SessionManager } from './SessionManager.js';
import { BaseCompatibleAgent } from './BaseCompatibleAgent.js';

// Context window management constants (defaults, overridable via settings)
const DEFAULT_MAX_CONTEXT_MESSAGES = 20;
const DEFAULT_MAX_ESTIMATED_TOKENS = 100000;
const CHARS_PER_TOKEN_ESTIMATE = 4;

// OpenAI-compatible message format
interface OpenAIMessage {
  role: 'user' | 'assistant' | 'system';
  content: string;
}

interface OpenAICompatibleResponse {
  choices?: Array<{
    message?: {
      role?: string;
      content?: string;
    };
    finish_reason?: string;
  }>;
  usage?: {
    prompt_tokens?: number;
    completion_tokens?: number;
    total_tokens?: number;
  };
  error?: {
    message?: string;
    code?: string;
  };
}

export class OpenAICompatibleAgent extends BaseCompatibleAgent {
  constructor(dbManager: DatabaseManager, sessionManager: SessionManager) {
    super(dbManager, sessionManager);
  }

  protected getProviderLabel(): string {
    return 'OpenAI-Compatible';
  }

  protected get baseUrlSettingKey(): string {
    return 'CLAUDE_MEM_OPENAI_COMPATIBLE_BASE_URL';
  }

  protected get modelSettingKey(): string {
    return 'CLAUDE_MEM_OPENAI_COMPATIBLE_MODEL';
  }

  protected getConfig(): { apiKey: string; baseUrl: string; model: string } {
    const settings = SettingsDefaultsManager.loadFromFile(USER_SETTINGS_PATH);

    // API key: settings file first, then OPENAI_API_KEY env var (optional for local endpoints)
    const apiKey = settings.CLAUDE_MEM_OPENAI_COMPATIBLE_API_KEY || process.env.OPENAI_API_KEY || '';
    // Base URL / model: settings file first, then env var fallbacks
    const baseUrl = settings.CLAUDE_MEM_OPENAI_COMPATIBLE_BASE_URL || process.env.CLAUDE_MEM_OPENAI_COMPATIBLE_BASE_URL || '';
    const model = settings.CLAUDE_MEM_OPENAI_COMPATIBLE_MODEL || process.env.CLAUDE_MEM_OPENAI_COMPATIBLE_MODEL || '';

    return { apiKey, baseUrl, model };
  }

  protected truncateHistory(history: ConversationMessage[]): ConversationMessage[] {
    const settings = SettingsDefaultsManager.loadFromFile(USER_SETTINGS_PATH);

    const maxMessages = parseInt(settings.CLAUDE_MEM_OPENAI_COMPATIBLE_MAX_CONTEXT_MESSAGES) || DEFAULT_MAX_CONTEXT_MESSAGES;
    const maxTokens = parseInt(settings.CLAUDE_MEM_OPENAI_COMPATIBLE_MAX_TOKENS) || DEFAULT_MAX_ESTIMATED_TOKENS;

    return truncateConversationHistory(history, {
      maxMessages,
      maxTokens,
      charsPerToken: CHARS_PER_TOKEN_ESTIMATE,
      providerName: 'OpenAI-Compatible'
    });
  }

  private conversationToOpenAIMessages(history: ConversationMessage[]): OpenAIMessage[] {
    return history.map(msg => ({
      role: msg.role === 'assistant' ? 'assistant' : 'user',
      content: msg.content
    }));
  }

  protected async queryMultiTurn(
    history: ConversationMessage[],
    apiKey: string,
    baseUrl: string,
    model: string
  ): Promise<{ content: string; inputTokens?: number; outputTokens?: number }> {
    const truncatedHistory = this.truncateHistory(history);
    const messages = this.conversationToOpenAIMessages(truncatedHistory);
    const estimatedTokens = estimateTokens(truncatedHistory.map(m => m.content).join(''), CHARS_PER_TOKEN_ESTIMATE);

    logger.debug('SDK', `Querying OpenAI-Compatible multi-turn (${model})`, {
      turns: truncatedHistory.length,
      estimatedTokens
    });

    const headers: Record<string, string> = {
      'Content-Type': 'application/json',
    };

    // Only add Authorization header when an API key is provided.
    // Omit entirely for local endpoints (e.g. Ollama) that require no auth.
    if (apiKey) {
      headers['Authorization'] = `Bearer ${apiKey}`;
    }

    const response = await fetch(baseUrl, {
      method: 'POST',
      headers,
      body: JSON.stringify({
        model,
        messages,
        temperature: 0.3,
        max_tokens: 4096,
      }),
    });

    if (!response.ok) {
      const errorText = await response.text();
      throw new Error(`OpenAI-Compatible API error: ${response.status} - ${errorText}`);
    }

    const data = await response.json() as OpenAICompatibleResponse;

    if (data.error) {
      throw new Error(`OpenAI-Compatible API error: ${data.error.code} - ${data.error.message}`);
    }

    if (!data.choices?.[0]?.message?.content) {
      logger.error('SDK', 'Empty response from OpenAI-Compatible API');
      return { content: '' };
    }

    const content = data.choices[0].message.content;
    const inputTokens = data.usage?.prompt_tokens;
    const outputTokens = data.usage?.completion_tokens;

    if (inputTokens !== undefined || outputTokens !== undefined) {
      logger.info('SDK', 'OpenAI-Compatible API usage', {
        model,
        inputTokens: inputTokens || 0,
        outputTokens: outputTokens || 0,
        totalTokens: (inputTokens || 0) + (outputTokens || 0),
        messagesInContext: truncatedHistory.length
      });
    }

    return { content, inputTokens, outputTokens };
  }
}

/**
 * Check if OpenAI-compatible provider is available (base URL and model configured)
 * API key is optional for local endpoints like Ollama
 */
export function isOpenAICompatibleAvailable(): boolean {
  const settings = SettingsDefaultsManager.loadFromFile(USER_SETTINGS_PATH);
  return !!(
    (settings.CLAUDE_MEM_OPENAI_COMPATIBLE_BASE_URL || process.env.CLAUDE_MEM_OPENAI_COMPATIBLE_BASE_URL) &&
    (settings.CLAUDE_MEM_OPENAI_COMPATIBLE_MODEL || process.env.CLAUDE_MEM_OPENAI_COMPATIBLE_MODEL)
  );
}

/**
 * Check if OpenAI-compatible provider is selected
 */
export function isOpenAICompatibleSelected(): boolean {
  const settings = SettingsDefaultsManager.loadFromFile(USER_SETTINGS_PATH);
  return settings.CLAUDE_MEM_PROVIDER === 'openai-compatible';
}
