/**
 * AnthropicCompatibleAgent: Anthropic Messages API observation extraction
 *
 * Supports any service implementing the Anthropic /v1/messages API:
 * DashScope (Bailian), and any other Anthropic-compatible proxy.
 *
 * Responsibility:
 * - Call any Anthropic-compatible REST API for observation extraction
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

// Anthropic Messages API message format
interface AnthropicMessage {
  role: 'user' | 'assistant';
  content: string;
}

interface AnthropicResponse {
  content?: Array<{
    type: 'text' | 'thinking';
    text?: string;
    thinking?: string;
  }>;
  usage?: {
    input_tokens?: number;
    output_tokens?: number;
  };
  error?: { type?: string; message?: string };
}

export class AnthropicCompatibleAgent extends BaseCompatibleAgent {
  constructor(dbManager: DatabaseManager, sessionManager: SessionManager) {
    super(dbManager, sessionManager);
  }

  protected getProviderLabel(): string {
    return 'Anthropic-Compatible';
  }

  protected get baseUrlSettingKey(): string {
    return 'CLAUDE_MEM_ANTHROPIC_COMPATIBLE_BASE_URL';
  }

  protected get modelSettingKey(): string {
    return 'CLAUDE_MEM_ANTHROPIC_COMPATIBLE_MODEL';
  }

  protected getConfig(): { apiKey: string; baseUrl: string; model: string } {
    const settings = SettingsDefaultsManager.loadFromFile(USER_SETTINGS_PATH);

    // API key: settings file first, then ANTHROPIC_API_KEY env var (optional for proxy endpoints)
    const apiKey = settings.CLAUDE_MEM_ANTHROPIC_COMPATIBLE_API_KEY || process.env.ANTHROPIC_API_KEY || '';
    // Base URL / model: settings file first, then env var fallbacks
    const baseUrl = settings.CLAUDE_MEM_ANTHROPIC_COMPATIBLE_BASE_URL || process.env.CLAUDE_MEM_ANTHROPIC_COMPATIBLE_BASE_URL || '';
    const model = settings.CLAUDE_MEM_ANTHROPIC_COMPATIBLE_MODEL || process.env.CLAUDE_MEM_ANTHROPIC_COMPATIBLE_MODEL || '';

    return { apiKey, baseUrl, model };
  }

  protected truncateHistory(history: ConversationMessage[]): ConversationMessage[] {
    const settings = SettingsDefaultsManager.loadFromFile(USER_SETTINGS_PATH);

    const maxMessages = parseInt(settings.CLAUDE_MEM_ANTHROPIC_COMPATIBLE_MAX_CONTEXT_MESSAGES) || DEFAULT_MAX_CONTEXT_MESSAGES;
    const maxTokens = parseInt(settings.CLAUDE_MEM_ANTHROPIC_COMPATIBLE_MAX_TOKENS) || DEFAULT_MAX_ESTIMATED_TOKENS;

    return truncateConversationHistory(history, {
      maxMessages,
      maxTokens,
      charsPerToken: CHARS_PER_TOKEN_ESTIMATE,
      providerName: 'Anthropic-Compatible'
    });
  }

  private conversationToAnthropicMessages(history: ConversationMessage[]): AnthropicMessage[] {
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
    const messages = this.conversationToAnthropicMessages(truncatedHistory);
    const estimatedTokens = estimateTokens(truncatedHistory.map(m => m.content).join(''), CHARS_PER_TOKEN_ESTIMATE);

    logger.debug('SDK', `Querying Anthropic-Compatible multi-turn (${model})`, {
      turns: truncatedHistory.length,
      estimatedTokens
    });

    const headers: Record<string, string> = {
      'Content-Type': 'application/json',
      'anthropic-version': '2023-06-01',
    };

    // Add x-api-key header if provided (optional for internal proxies)
    if (apiKey) {
      headers['x-api-key'] = apiKey;
    }

    const response = await fetch(baseUrl, {
      method: 'POST',
      headers,
      body: JSON.stringify({
        model,
        messages,
        max_tokens: 4096,
      }),
    });

    if (!response.ok) {
      const errorText = await response.text();
      throw new Error(`AnthropicCompatibleAgent API error: ${response.status} - ${errorText}`);
    }

    const data = await response.json() as AnthropicResponse;

    if (data.error) {
      throw new Error(`AnthropicCompatibleAgent API error: ${data.error.type} - ${data.error.message}`);
    }

    // Extract text block — skip thinking blocks
    const textBlock = data.content?.find(b => b.type === 'text');
    const content = textBlock?.text || '';

    const inputTokens = data.usage?.input_tokens;
    const outputTokens = data.usage?.output_tokens;
    const totalTokens = (inputTokens || 0) + (outputTokens || 0);

    if (totalTokens > 0) {
      logger.info('SDK', 'Anthropic-Compatible API usage', {
        model,
        inputTokens: inputTokens || 0,
        outputTokens: outputTokens || 0,
        totalTokens,
        messagesInContext: truncatedHistory.length
      });
    }

    if (!content) {
      logger.error('SDK', 'Empty response from Anthropic-Compatible API');
      return { content: '' };
    }

    return { content, inputTokens, outputTokens };
  }
}

/**
 * Check if Anthropic-compatible provider is available (base URL and model configured)
 * API key is optional for internal proxy endpoints
 */
export function isAnthropicCompatibleAvailable(): boolean {
  const settings = SettingsDefaultsManager.loadFromFile(USER_SETTINGS_PATH);
  return !!(
    (settings.CLAUDE_MEM_ANTHROPIC_COMPATIBLE_BASE_URL || process.env.CLAUDE_MEM_ANTHROPIC_COMPATIBLE_BASE_URL) &&
    (settings.CLAUDE_MEM_ANTHROPIC_COMPATIBLE_MODEL || process.env.CLAUDE_MEM_ANTHROPIC_COMPATIBLE_MODEL)
  );
}

/**
 * Check if Anthropic-compatible provider is selected
 */
export function isAnthropicCompatibleSelected(): boolean {
  const settings = SettingsDefaultsManager.loadFromFile(USER_SETTINGS_PATH);
  return settings.CLAUDE_MEM_PROVIDER === 'anthropic-compatible';
}
