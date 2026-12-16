import { NYX_COGNITIVE_SCHEMA } from '#lib/constants/index.ts';
import {
	NyxCognitiveMethodStatus,
	NyxDecisionCheckpointStatus,
	NyxTieBreak
} from '#lib/enums/index.ts';
import {
	createDefaultNyxCognitiveConfig,
	parseNyxCognitiveConfig,
	parseNyxCognitiveMethod,
	parseNyxDecisionCheckpoint,
	parseNyxRoutingConfig
} from '#lib/utils/nyx-cognitive.ts';
import { describe, expect, it } from 'vitest';

const timestamp = '2026-12-16T20:00:00.000Z';

function checkpoint(id = 'decision-1') {
	return {
		architecture: 'XLM-RoBERTa',
		createdAt: timestamp,
		description: 'NYX decision helper',
		id,
		metrics: { pairwiseAccuracy: 0.9138 },
		name: 'Inclusive router',
		path: 'D:\\NYX\\decision\\inclusive.pt',
		status: NyxDecisionCheckpointStatus.CONFIGURED,
		updatedAt: timestamp,
		version: '20261206'
	};
}

function method(id = 'SUB-009-04', priority = 0) {
	return {
		enabled: true,
		id,
		name: 'Debugging Correctness',
		priority,
		status: NyxCognitiveMethodStatus.CONFIGURED,
		threshold: null
	};
}

function config() {
	return {
		activeCheckpointId: 'decision-1',
		checkpoints: [checkpoint()],
		methods: [method()],
		routing: {
			abstentionThreshold: 0.2,
			confidenceThreshold: 0.5,
			fallbackMethodId: 'SUB-009-04',
			maxSelectedMethods: 2,
			tieBreak: NyxTieBreak.PRIORITY
		},
		schema: NYX_COGNITIVE_SCHEMA
	};
}

describe('NYX cognitive engine configuration', () => {
	it('starts without claiming a checkpoint is loaded', () => {
		const value = createDefaultNyxCognitiveConfig();

		expect(value.schema).toBe(NYX_COGNITIVE_SCHEMA);
		expect(value.activeCheckpointId).toBeNull();
		expect(value.checkpoints).toEqual([]);
		expect(value.methods).toEqual([]);
	});

	it('parses decision checkpoint metrics without changing them', () => {
		const value = parseNyxDecisionCheckpoint(checkpoint());

		expect(value.metrics.pairwiseAccuracy).toBe(0.9138);
		expect(value.path).toBe('D:\\NYX\\decision\\inclusive.pt');
	});

	it('rejects non-finite decision checkpoint metrics', () => {
		expect(() =>
			parseNyxDecisionCheckpoint({ ...checkpoint(), metrics: { loss: Number.NaN } })
		).toThrow('Invalid metric loss.');
	});

	it.each([-0.01, 1.01])('rejects an out-of-range threshold: %s', (value) => {
		expect(() =>
			parseNyxRoutingConfig({
				...config().routing,
				confidenceThreshold: value
			})
		).toThrow('Confidence threshold must be between 0 and 1.');
	});

	it('accepts an unknown but valid configured method id', () => {
		const value = parseNyxCognitiveMethod(method('DOM-FUTURE-01'));

		expect(value.id).toBe('DOM-FUTURE-01');
		expect(value.status).toBe(NyxCognitiveMethodStatus.CONFIGURED);
	});

	it('rejects duplicate checkpoint ids', () => {
		expect(() =>
			parseNyxCognitiveConfig({ ...config(), checkpoints: [checkpoint(), checkpoint()] })
		).toThrow('Decision checkpoint ids must be unique.');
	});

	it('rejects duplicate method ids', () => {
		expect(() => parseNyxCognitiveConfig({ ...config(), methods: [method(), method()] })).toThrow(
			'Cognitive method ids must be unique.'
		);
	});

	it('clears an absent active checkpoint reference', () => {
		const value = parseNyxCognitiveConfig({ ...config(), activeCheckpointId: 'missing' });

		expect(value.activeCheckpointId).toBeNull();
	});

	it('preserves a validated manifest through a JSON round trip', () => {
		const first = parseNyxCognitiveConfig(config());
		const second = parseNyxCognitiveConfig(JSON.parse(JSON.stringify(first)));

		expect(second).toEqual(first);
	});

	it('rejects unknown schemas', () => {
		expect(() => parseNyxCognitiveConfig({ ...config(), schema: 'nyx.cognitive.v2' })).toThrow(
			`Unsupported cognitive schema. Expected ${NYX_COGNITIVE_SCHEMA}.`
		);
	});
});
