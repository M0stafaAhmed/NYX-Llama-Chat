import {
	NYX_COGNITIVE_METHOD_ID_MAX_CHARS,
	NYX_COGNITIVE_METHOD_LIMIT,
	NYX_COGNITIVE_METHOD_NAME_MAX_CHARS,
	NYX_COGNITIVE_SCHEMA,
	NYX_COGNITIVE_VERSION_MAX_CHARS,
	NYX_DECISION_CHECKPOINT_LIMIT,
	NYX_RESOURCE_DESCRIPTION_MAX_CHARS,
	NYX_RESOURCE_NAME_MAX_CHARS,
	NYX_RESOURCE_PATH_MAX_CHARS
} from '#lib/constants/index.ts';
import {
	NyxCognitiveMethodStatus,
	NyxDecisionCheckpointStatus,
	NyxTieBreak
} from '#lib/enums/index.ts';
import type {
	NyxCognitiveConfig,
	NyxCognitiveMethod,
	NyxDecisionCheckpoint,
	NyxRoutingConfig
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

function finiteNumber(value: unknown, field: string): number {
	if (typeof value !== 'number' || !Number.isFinite(value)) throw new Error(`Invalid ${field}.`);

	return value;
}

function threshold(value: unknown, field: string): number {
	const parsed = finiteNumber(value, field);

	if (parsed < 0 || parsed > 1) throw new Error(`${field} must be between 0 and 1.`);

	return parsed;
}

function parseMetrics(value: unknown): Record<string, number> {
	const metrics = record(value ?? {}, 'Invalid decision checkpoint metrics.');

	return Object.fromEntries(
		Object.entries(metrics).map(([key, metric]) => {
			const parsedKey = text(key, 'metric name', 80, true);

			return [parsedKey, finiteNumber(metric, `metric ${parsedKey}`)];
		})
	);
}

export function createDefaultNyxCognitiveConfig(): NyxCognitiveConfig {
	return {
		activeCheckpointId: null,
		checkpoints: [],
		methods: [],
		routing: {
			abstentionThreshold: 0.2,
			confidenceThreshold: 0.5,
			fallbackMethodId: null,
			maxSelectedMethods: 2,
			tieBreak: NyxTieBreak.PRIORITY
		},
		schema: NYX_COGNITIVE_SCHEMA
	};
}

export function parseNyxDecisionCheckpoint(value: unknown): NyxDecisionCheckpoint {
	const checkpoint = record(value, 'Invalid decision checkpoint.');

	if (
		!Object.values(NyxDecisionCheckpointStatus).includes(
			checkpoint.status as NyxDecisionCheckpointStatus
		)
	)
		throw new Error('Invalid decision checkpoint status.');

	return {
		architecture: text(checkpoint.architecture, 'decision checkpoint architecture', 120),
		createdAt: timestamp(checkpoint.createdAt),
		description: text(
			checkpoint.description,
			'decision checkpoint description',
			NYX_RESOURCE_DESCRIPTION_MAX_CHARS
		),
		id: text(checkpoint.id, 'decision checkpoint id', 80, true),
		metrics: parseMetrics(checkpoint.metrics),
		name: text(checkpoint.name, 'decision checkpoint name', NYX_RESOURCE_NAME_MAX_CHARS, true),
		path: text(checkpoint.path, 'decision checkpoint path', NYX_RESOURCE_PATH_MAX_CHARS, true),
		status: checkpoint.status as NyxDecisionCheckpointStatus,
		updatedAt: timestamp(checkpoint.updatedAt),
		version: text(
			checkpoint.version,
			'decision checkpoint version',
			NYX_COGNITIVE_VERSION_MAX_CHARS
		)
	};
}

export function parseNyxCognitiveMethod(value: unknown): NyxCognitiveMethod {
	const method = record(value, 'Invalid cognitive method.');

	if (!Object.values(NyxCognitiveMethodStatus).includes(method.status as NyxCognitiveMethodStatus))
		throw new Error('Invalid cognitive method status.');

	const priority = finiteNumber(method.priority, 'method priority');

	if (!Number.isInteger(priority) || priority < 0 || priority >= NYX_COGNITIVE_METHOD_LIMIT)
		throw new Error('Method priority is out of range.');

	return {
		enabled: method.enabled === true,
		id: text(method.id, 'cognitive method id', NYX_COGNITIVE_METHOD_ID_MAX_CHARS, true),
		name: text(method.name, 'cognitive method name', NYX_COGNITIVE_METHOD_NAME_MAX_CHARS, true),
		priority,
		status: method.status as NyxCognitiveMethodStatus,
		threshold: method.threshold === null ? null : threshold(method.threshold, 'Method threshold')
	};
}

export function parseNyxRoutingConfig(value: unknown): NyxRoutingConfig {
	const routing = record(value, 'Invalid routing configuration.');
	const maxSelectedMethods = finiteNumber(routing.maxSelectedMethods, 'maximum selected methods');

	if (!Number.isInteger(maxSelectedMethods) || maxSelectedMethods < 1 || maxSelectedMethods > 32)
		throw new Error('Maximum selected methods must be an integer between 1 and 32.');

	if (!Object.values(NyxTieBreak).includes(routing.tieBreak as NyxTieBreak))
		throw new Error('Invalid tie-breaking behavior.');

	return {
		abstentionThreshold: threshold(routing.abstentionThreshold, 'Abstention threshold'),
		confidenceThreshold: threshold(routing.confidenceThreshold, 'Confidence threshold'),
		fallbackMethodId:
			routing.fallbackMethodId === null
				? null
				: text(
						routing.fallbackMethodId,
						'fallback method id',
						NYX_COGNITIVE_METHOD_ID_MAX_CHARS,
						true
					),
		maxSelectedMethods,
		tieBreak: routing.tieBreak as NyxTieBreak
	};
}

export function parseNyxCognitiveConfig(value: unknown): NyxCognitiveConfig {
	const config = record(value, 'Invalid cognitive configuration.');

	if (config.schema !== NYX_COGNITIVE_SCHEMA)
		throw new Error(`Unsupported cognitive schema. Expected ${NYX_COGNITIVE_SCHEMA}.`);

	if (
		!Array.isArray(config.checkpoints) ||
		config.checkpoints.length > NYX_DECISION_CHECKPOINT_LIMIT
	)
		throw new Error('Invalid decision checkpoint list.');

	if (!Array.isArray(config.methods) || config.methods.length > NYX_COGNITIVE_METHOD_LIMIT)
		throw new Error('Invalid cognitive method list.');

	const checkpoints = config.checkpoints.map(parseNyxDecisionCheckpoint);
	const methods = config.methods.map(parseNyxCognitiveMethod);

	if (new Set(checkpoints.map(({ id }) => id)).size !== checkpoints.length)
		throw new Error('Decision checkpoint ids must be unique.');

	if (new Set(methods.map(({ id }) => id)).size !== methods.length)
		throw new Error('Cognitive method ids must be unique.');

	if (new Set(methods.map(({ priority }) => priority)).size !== methods.length)
		throw new Error('Cognitive method priorities must be unique.');

	const routing = parseNyxRoutingConfig(config.routing);
	const methodIds = new Set(methods.map(({ id }) => id));

	if (routing.fallbackMethodId !== null && !methodIds.has(routing.fallbackMethodId))
		throw new Error('Fallback method must reference a registered cognitive method.');

	const activeCheckpointId =
		typeof config.activeCheckpointId === 'string' &&
		checkpoints.some(({ id }) => id === config.activeCheckpointId)
			? config.activeCheckpointId
			: null;

	return {
		activeCheckpointId,
		checkpoints,
		methods: methods.toSorted((a, b) => a.priority - b.priority),
		routing,
		schema: NYX_COGNITIVE_SCHEMA
	};
}
