import { NYX_MODEL_KNOWLEDGE_SCHEMA } from '#lib/constants/index.ts';
import {
	createDefaultNyxModelKnowledgeConfig,
	parseNyxCheckpoint,
	parseNyxModelKnowledgeConfig
} from '#lib/utils/nyx-model-knowledge.ts';
import { describe, expect, it } from 'vitest';

const timestamp = '2026-12-16T19:00:00.000Z';

function checkpoint(id = 'checkpoint-1') {
	return {
		architecture: 'Mistral',
		createdAt: timestamp,
		description: 'Local inference model',
		id,
		metrics: { pairwiseAccuracy: 0.9138 },
		name: 'NYX primary',
		path: 'D:\\NYX\\models\\nyx.gguf',
		quantization: 'Q4_K_M',
		status: 'unverified',
		updatedAt: timestamp
	};
}

describe('NYX model and knowledge configuration', () => {
	it('starts without pretending a checkpoint is loaded', () => {
		const config = createDefaultNyxModelKnowledgeConfig();

		expect(config.schema).toBe(NYX_MODEL_KNOWLEDGE_SCHEMA);
		expect(config.activeCheckpointId).toBeNull();
		expect(config.checkpoints).toEqual([]);
	});

	it('preserves finite checkpoint metrics', () => {
		const parsed = parseNyxCheckpoint(checkpoint());

		expect(parsed.metrics.pairwiseAccuracy).toBe(0.9138);
		expect(parsed.path).toBe('D:\\NYX\\models\\nyx.gguf');
	});

	it('rejects duplicate checkpoint ids', () => {
		expect(() =>
			parseNyxModelKnowledgeConfig({
				activeCheckpointId: 'checkpoint-1',
				checkpoints: [checkpoint(), checkpoint()],
				knowledgeSources: [],
				schema: NYX_MODEL_KNOWLEDGE_SCHEMA
			})
		).toThrow('Checkpoint ids must be unique.');
	});

	it('drops an active selection that is absent from the imported manifest', () => {
		const parsed = parseNyxModelKnowledgeConfig({
			activeCheckpointId: 'missing',
			checkpoints: [checkpoint()],
			knowledgeSources: [],
			schema: NYX_MODEL_KNOWLEDGE_SCHEMA
		});

		expect(parsed.activeCheckpointId).toBeNull();
	});

	it('rejects non-finite metrics', () => {
		expect(() => parseNyxCheckpoint({ ...checkpoint(), metrics: { loss: Number.NaN } })).toThrow(
			'Checkpoint metrics must contain finite numbers.'
		);
	});
});
