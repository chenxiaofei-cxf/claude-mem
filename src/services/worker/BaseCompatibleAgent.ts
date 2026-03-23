/**
 * BaseCompatibleAgent: Shared session-flow logic for REST-based compatible providers.
 *
 * Both OpenAICompatibleAgent and AnthropicCompatibleAgent follow identical session
 * lifecycle patterns (init → observe → summarize) and differ only in their HTTP layer
 * (request/response shapes, auth headers).  This base class owns the shared control
 * flow so that future fixes land in one place.
 *
 * Subclasses must implement:
 *   - getProviderLabel()          – human-readable name used in logs / errors
 *   - baseUrlSettingKey / modelSettingKey – setting key names for ProviderConfigurationError
 *   - getConfig()                 – read apiKey, baseUrl, model from settings / env
 *   - truncateHistory()           – apply provider-specific token limits
 *   - queryMultiTurn()            – the actual HTTP call + response parsing
 */

import { buildContinuationPrompt, buildInitPrompt, buildObservationPrompt, buildSummaryPrompt } from '../../sdk/prompts.js';
import {
  ProviderConfigurationError,
  validateProviderBaseUrl
} from '../../utils/error-messages.js';
import { logger } from '../../utils/logger.js';
import { ModeManager } from '../domain/ModeManager.js';
import type { ActiveSession, ConversationMessage } from '../worker-types.js';
import { DatabaseManager } from './DatabaseManager.js';
import { SessionManager } from './SessionManager.js';
import {
  isAbortError,
  processAgentResponse,
  shouldFallbackToClaude,
  type FallbackAgent,
  type WorkerRef
} from './agents/index.js';

export abstract class BaseCompatibleAgent {
  protected dbManager: DatabaseManager;
  protected sessionManager: SessionManager;
  protected fallbackAgent: FallbackAgent | null = null;

  constructor(dbManager: DatabaseManager, sessionManager: SessionManager) {
    this.dbManager = dbManager;
    this.sessionManager = sessionManager;
  }

  setFallbackAgent(agent: FallbackAgent): void {
    this.fallbackAgent = agent;
  }

  // ---- Abstract contract ----

  /** Human-readable provider label used in log messages and error strings. */
  protected abstract getProviderLabel(): string;

  /** Settings key name for the base URL (used in ProviderConfigurationError). */
  protected abstract get baseUrlSettingKey(): string;

  /** Settings key name for the model (used in ProviderConfigurationError). */
  protected abstract get modelSettingKey(): string;

  /** Load provider config from settings / env vars. */
  protected abstract getConfig(): { apiKey: string; baseUrl: string; model: string };

  /** Apply provider-specific context-window limits to the conversation history. */
  protected abstract truncateHistory(history: ConversationMessage[]): ConversationMessage[];

  /**
   * Execute one HTTP round-trip against the provider REST API and return the
   * assistant text content together with token usage.
   */
  protected abstract queryMultiTurn(
    history: ConversationMessage[],
    apiKey: string,
    baseUrl: string,
    model: string
  ): Promise<{ content: string; inputTokens?: number; outputTokens?: number }>;

  // ---- Shared session flow ----

  async startSession(session: ActiveSession, worker?: WorkerRef): Promise<void> {
    try {
      const { apiKey, baseUrl, model } = this.getConfig();
      const providerLabel = this.getProviderLabel();

      if (!baseUrl) {
        throw new ProviderConfigurationError(providerLabel, this.baseUrlSettingKey);
      }
      validateProviderBaseUrl(providerLabel, baseUrl);
      if (!model) {
        throw new ProviderConfigurationError(providerLabel, this.modelSettingKey);
      }

      // Generate synthetic memorySessionId (stateless REST API has no native session concept)
      if (!session.memorySessionId) {
        const prefix = providerLabel.toLowerCase();
        const syntheticMemorySessionId = `${prefix}-${session.contentSessionId}-${Date.now()}`;
        session.memorySessionId = syntheticMemorySessionId;
        this.dbManager.getSessionStore().updateMemorySessionId(session.sessionDbId, syntheticMemorySessionId);
        logger.info('SESSION', `MEMORY_ID_GENERATED | sessionDbId=${session.sessionDbId} | provider=${providerLabel}`);
      }

      const mode = ModeManager.getInstance().getActiveMode();

      const initPrompt = session.lastPromptNumber === 1
        ? buildInitPrompt(session.project, session.contentSessionId, session.userPrompt, mode)
        : buildContinuationPrompt(session.userPrompt, session.lastPromptNumber, session.contentSessionId, mode);

      session.conversationHistory.push({ role: 'user', content: initPrompt });
      const initResponse = await this.queryMultiTurn(session.conversationHistory, apiKey, baseUrl, model);

      if (initResponse.content) {
        const inputTokens = initResponse.inputTokens || 0;
        const outputTokens = initResponse.outputTokens || 0;
        session.cumulativeInputTokens += inputTokens;
        session.cumulativeOutputTokens += outputTokens;

        await processAgentResponse(
          initResponse.content,
          session,
          this.dbManager,
          this.sessionManager,
          worker,
          inputTokens + outputTokens,
          null,
          providerLabel,
          undefined
        );
      } else {
        logger.error('SDK', `Empty ${providerLabel} init response - session may lack context`, {
          sessionId: session.sessionDbId,
          model
        });
      }

      let lastCwd: string | undefined;

      for await (const message of this.sessionManager.getMessageIterator(session.sessionDbId)) {
        session.processingMessageIds.push(message._persistentId);

        if (message.cwd) {
          lastCwd = message.cwd;
        }
        const originalTimestamp = session.earliestPendingTimestamp;

        if (message.type === 'observation') {
          if (message.prompt_number !== undefined) {
            session.lastPromptNumber = message.prompt_number;
          }

          if (!session.memorySessionId) {
            throw new Error('Cannot process observations: memorySessionId not yet captured.');
          }

          const obsPrompt = buildObservationPrompt({
            id: 0,
            tool_name: message.tool_name!,
            tool_input: JSON.stringify(message.tool_input),
            tool_output: JSON.stringify(message.tool_response),
            created_at_epoch: originalTimestamp ?? Date.now(),
            cwd: message.cwd
          });

          session.conversationHistory.push({ role: 'user', content: obsPrompt });
          const obsResponse = await this.queryMultiTurn(session.conversationHistory, apiKey, baseUrl, model);

          let tokensUsed = 0;
          if (obsResponse.content) {
            const inputTokens = obsResponse.inputTokens || 0;
            const outputTokens = obsResponse.outputTokens || 0;
            tokensUsed = inputTokens + outputTokens;
            session.cumulativeInputTokens += inputTokens;
            session.cumulativeOutputTokens += outputTokens;
          }

          await processAgentResponse(
            obsResponse.content || '',
            session,
            this.dbManager,
            this.sessionManager,
            worker,
            tokensUsed,
            originalTimestamp,
            providerLabel,
            lastCwd
          );

        } else if (message.type === 'summarize') {
          if (!session.memorySessionId) {
            throw new Error('Cannot process summary: memorySessionId not yet captured.');
          }

          const summaryPrompt = buildSummaryPrompt({
            id: session.sessionDbId,
            memory_session_id: session.memorySessionId,
            project: session.project,
            user_prompt: session.userPrompt,
            last_assistant_message: message.last_assistant_message || ''
          }, mode);

          session.conversationHistory.push({ role: 'user', content: summaryPrompt });
          const summaryResponse = await this.queryMultiTurn(session.conversationHistory, apiKey, baseUrl, model);

          let tokensUsed = 0;
          if (summaryResponse.content) {
            const inputTokens = summaryResponse.inputTokens || 0;
            const outputTokens = summaryResponse.outputTokens || 0;
            tokensUsed = inputTokens + outputTokens;
            session.cumulativeInputTokens += inputTokens;
            session.cumulativeOutputTokens += outputTokens;
          }

          await processAgentResponse(
            summaryResponse.content || '',
            session,
            this.dbManager,
            this.sessionManager,
            worker,
            tokensUsed,
            originalTimestamp,
            providerLabel,
            lastCwd
          );
        }
      }

      const sessionDuration = Date.now() - session.startTime;
      logger.success('SDK', `${providerLabel} agent completed`, {
        sessionId: session.sessionDbId,
        duration: `${(sessionDuration / 1000).toFixed(1)}s`,
        historyLength: session.conversationHistory.length,
        model
      });

    } catch (error: unknown) {
      if (isAbortError(error)) {
        logger.warn('SDK', `${this.getProviderLabel()} agent aborted`, { sessionId: session.sessionDbId });
        throw error;
      }

      if (shouldFallbackToClaude(error) && this.fallbackAgent) {
        logger.warn('SDK', `${this.getProviderLabel()} API failed, falling back to Claude SDK`, {
          sessionDbId: session.sessionDbId,
          error: error instanceof Error ? error.message : String(error),
          historyLength: session.conversationHistory.length
        });
        return this.fallbackAgent.startSession(session, worker);
      }

      logger.failure('SDK', `${this.getProviderLabel()} agent error`, { sessionDbId: session.sessionDbId }, error as Error);
      throw error;
    }
  }
}
