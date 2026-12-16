import {
	NYX_CHECKPOINT_LIMIT,
	NYX_KNOWLEDGE_SOURCE_LIMIT,
	NYX_MODEL_KNOWLEDGE_SCHEMA,
	NYX_RESOURCE_DESCRIPTION_MAX_CHARS,
	NYX_RESOURCE_NAME_MAX_CHARS,
	NYX_RESOURCE_PATH_MAX_CHARS
} from '#lib/constants/index.ts';
import type {
	NyxCheckpoint,
	NyxKnowledgeSource,
	NyxModelKnowledgeConfig,
	NyxResourceStatus
} from '#lib/types/index.ts';

function record(value: unknown, message: string): Record<string, unknown> {
	if (typeof value !== 'object' || value === null || Array.isArray(value)) throw new Error(message);

	return value as Record<string, unknown>;
}

function text(value: unknown, field: string, limit: number, required = false): string {
	if (typeof value !== 'string' || value.length > limit) throw new Error(`Invalid ${field}.`);

	const parsed = value.trim();

	if (required && !parsed) throw new Error(`${field} is required.`);

	return parsed;
}

function timestamp(value: unknown): string {
	const parsed = text(value, 'timestamp', 40, true);

	if (!Number.isFinite(Date.parse(parsed))) throw new Error('Invalid timestamp.');

	return parsed;
}

function status(value: unknown, allowIncompatible: boolean): NyxResourceStatus {
	const allowed: NyxResourceStatus[] = allowIncompatible
		? ['available', 'unverified', 'missing', 'incompatible']
		: ['available', 'unverified', 'missing'];

	if (!allowed.includes(value as NyxResourceStatus)) throw new Error('Invalid resource status.');

	return value as NyxResourceStatus;
}

export function createDefaultNyxModelKnowledgeConfig(): NyxModelKnowledgeConfig {
	return {
		activeCheckpointId: null,
		checkpoints: [],
		knowledgeSources: [],
		schema: NYX_MODEL_KNOWLEDGE_SCHEMA
	};
}

export function parseNyxCheckpoint(value: unknown): NyxCheckpoint {
	const entry = record(value, 'Invalid checkpoint.');
	const metricsRecord = record(entry.metrics ?? {}, 'Invalid checkpoint metrics.');
	const metrics = Object.fromEntries(
		Object.entries(metricsRecord).map(([key, metric]) => {
			if (!key.trim() || typeof metric !== 'number' || !Number.isFinite(metric))
				throw new Error('Checkpoint metrics must contain finite numbers.');

			return [key.trim().slice(0, 80), metric];
		})
	);

	return {
		architecture: text(entry.architecture, 'checkpoint architecture', 120),
		createdAt: timestamp(entry.createdAt),
		description: text(
			entry.description,
			'checkpoint description',
			NYX_RESOURCE_DESCRIPTION_MAX_CHARS
		),
		id: text(entry.id, 'checkpoint id', 80, true),
		metrics,
		name: text(entry.name, 'checkpoint name', NYX_RESOURCE_NAME_MAX_CHARS, true),
		path: text(entry.path, 'checkpoint path', NYX_RESOURCE_PATH_MAX_CHARS, true),
		quantization: text(entry.quantization, 'checkpoint quantization', 80),
		status: status(entry.status, true),
		updatedAt: timestamp(entry.updatedAt)
	};
}

export function parseNyxKnowledgeSource(value: unknown): NyxKnowledgeSource {
	const entry = record(value, 'Invalid knowledge source.');

	if (!['file', 'directory', 'manifest'].includes(entry.kind as string))
		throw new Error('Invalid knowledge source kind.');

	return {
		createdAt: timestamp(entry.createdAt),
		description: text(
			entry.description,
			'knowledge source description',
			NYX_RESOURCE_DESCRIPTION_MAX_CHARS
		),
		enabled: entry.enabled === true,
		id: text(entry.id, 'knowledge source id', 80, true),
		kind: entry.kind as NyxKnowledgeSource['kind'],
		name: text(entry.name, 'knowledge source name', NYX_RESOURCE_NAME_MAX_CHARS, true),
		path: text(entry.path, 'knowledge source path', NYX_RESOURCE_PATH_MAX_CHARS, true),
		status: status(entry.status, false) as NyxKnowledgeSource['status'],
		updatedAt: timestamp(entry.updatedAt)
	};
}

export function parseNyxModelKnowledgeConfig(value: unknown): NyxModelKnowledgeConfig {
	const config = record(value, 'Invalid model and knowledge configuration.');

	if (config.schema !== NYX_MODEL_KNOWLEDGE_SCHEMA)
		throw new Error(
			`Unsupported model and knowledge schema. Expected ${NYX_MODEL_KNOWLEDGE_SCHEMA}.`
		);

	if (!Array.isArray(config.checkpoints) || config.checkpoints.length > NYX_CHECKPOINT_LIMIT)
		throw new Error('Invalid checkpoint list.');

	if (
		!Array.isArray(config.knowledgeSources) ||
		config.knowledgeSources.length > NYX_KNOWLEDGE_SOURCE_LIMIT
	)
		throw new Error('Invalid knowledge source list.');

	const checkpoints = config.checkpoints.map(parseNyxCheckpoint);
	const knowledgeSources = config.knowledgeSources.map(parseNyxKnowledgeSource);

	if (new Set(checkpoints.map(({ id }) => id)).size !== checkpoints.length)
		throw new Error('Checkpoint ids must be unique.');

	if (new Set(knowledgeSources.map(({ id }) => id)).size !== knowledgeSources.length)
		throw new Error('Knowledge source ids must be unique.');

	const activeCheckpointId =
		typeof config.activeCheckpointId === 'string' &&
		checkpoints.some(({ id }) => id === config.activeCheckpointId)
			? config.activeCheckpointId
			: null;

	return { activeCheckpointId, checkpoints, knowledgeSources, schema: NYX_MODEL_KNOWLEDGE_SCHEMA };
}
