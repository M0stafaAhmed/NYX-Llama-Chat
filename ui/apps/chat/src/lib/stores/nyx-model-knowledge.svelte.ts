import {
	NYX_CHECKPOINT_LIMIT,
	NYX_KNOWLEDGE_SOURCE_LIMIT,
	NYX_MODEL_KNOWLEDGE_LOCALSTORAGE_KEY
} from '#lib/constants/index.ts';
import type {
	NyxCheckpoint,
	NyxKnowledgeSource,
	NyxModelKnowledgeConfig
} from '#lib/types/index.ts';
import {
	createDefaultNyxModelKnowledgeConfig,
	parseNyxCheckpoint,
	parseNyxKnowledgeSource,
	parseNyxModelKnowledgeConfig
} from '#lib/utils/nyx-model-knowledge.ts';
import { browser } from '$app/env';

class NyxModelKnowledgeStore {
	config = $state<NyxModelKnowledgeConfig>(createDefaultNyxModelKnowledgeConfig());
	initialized = $state(false);

	get activeCheckpoint(): NyxCheckpoint | null {
		return this.config.checkpoints.find(({ id }) => id === this.config.activeCheckpointId) ?? null;
	}

	addCheckpoint(value: NyxCheckpoint): void {
		if (this.config.checkpoints.length >= NYX_CHECKPOINT_LIMIT)
			throw new Error(`A maximum of ${NYX_CHECKPOINT_LIMIT} checkpoints is supported.`);

		const checkpoint = parseNyxCheckpoint(value);

		if (this.config.checkpoints.some(({ id }) => id === checkpoint.id))
			throw new Error('A checkpoint with this id already exists.');

		this.config.checkpoints.push(checkpoint);
		this.config.activeCheckpointId = checkpoint.id;
		this.persist();
	}

	addKnowledgeSource(value: NyxKnowledgeSource): void {
		if (this.config.knowledgeSources.length >= NYX_KNOWLEDGE_SOURCE_LIMIT)
			throw new Error(`A maximum of ${NYX_KNOWLEDGE_SOURCE_LIMIT} knowledge sources is supported.`);

		const source = parseNyxKnowledgeSource(value);

		if (this.config.knowledgeSources.some(({ id }) => id === source.id))
			throw new Error('A knowledge source with this id already exists.');

		this.config.knowledgeSources.push(source);
		this.persist();
	}

	initialize(): void {
		if (this.initialized || !browser) return;

		try {
			const stored = localStorage.getItem(NYX_MODEL_KNOWLEDGE_LOCALSTORAGE_KEY);

			if (stored) this.config = parseNyxModelKnowledgeConfig(JSON.parse(stored));
		} catch (error) {
			console.error('Failed to load NYX model and knowledge configuration:', error);
			this.config = createDefaultNyxModelKnowledgeConfig();
		}
		this.initialized = true;
	}

	removeCheckpoint(id: string): void {
		this.config.checkpoints = this.config.checkpoints.filter((entry) => entry.id !== id);

		if (this.config.activeCheckpointId === id) this.config.activeCheckpointId = null;

		this.persist();
	}

	removeKnowledgeSource(id: string): void {
		this.config.knowledgeSources = this.config.knowledgeSources.filter((entry) => entry.id !== id);
		this.persist();
	}

	replaceConfig(value: NyxModelKnowledgeConfig): void {
		this.config = parseNyxModelKnowledgeConfig(value);
		this.persist();
	}

	selectCheckpoint(id: string | null): void {
		if (id !== null && !this.config.checkpoints.some((entry) => entry.id === id)) return;

		this.config.activeCheckpointId = id;
		this.persist();
	}

	toggleKnowledgeSource(id: string): void {
		const source = this.config.knowledgeSources.find((entry) => entry.id === id);

		if (!source) return;

		source.enabled = !source.enabled;
		source.updatedAt = new Date().toISOString();
		this.persist();
	}

	private persist(): void {
		if (!browser) return;

		try {
			localStorage.setItem(NYX_MODEL_KNOWLEDGE_LOCALSTORAGE_KEY, JSON.stringify(this.config));
		} catch (error) {
			console.error('Failed to persist NYX model and knowledge configuration:', error);
		}
	}
}

export const nyxModelKnowledgeStore = new NyxModelKnowledgeStore();
