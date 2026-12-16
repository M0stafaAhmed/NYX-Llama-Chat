import {
	NYX_COGNITIVE_LOCALSTORAGE_KEY,
	NYX_COGNITIVE_METHOD_LIMIT,
	NYX_DECISION_CHECKPOINT_LIMIT
} from '#lib/constants/index.ts';
import type {
	NyxCognitiveConfig,
	NyxCognitiveMethod,
	NyxDecisionCheckpoint,
	NyxRoutingConfig
} from '#lib/types/index.ts';
import {
	createDefaultNyxCognitiveConfig,
	parseNyxCognitiveConfig,
	parseNyxCognitiveMethod,
	parseNyxDecisionCheckpoint,
	parseNyxRoutingConfig
} from '#lib/utils/nyx-cognitive.ts';
import { browser } from '$app/env';

class NyxCognitiveStore {
	config = $state<NyxCognitiveConfig>(createDefaultNyxCognitiveConfig());
	initialized = $state(false);

	get activeCheckpoint(): NyxDecisionCheckpoint | null {
		return this.config.checkpoints.find(({ id }) => id === this.config.activeCheckpointId) ?? null;
	}

	addCheckpoint(value: NyxDecisionCheckpoint): void {
		if (this.config.checkpoints.length >= NYX_DECISION_CHECKPOINT_LIMIT)
			throw new Error(
				`A maximum of ${NYX_DECISION_CHECKPOINT_LIMIT} decision checkpoints is supported.`
			);

		const checkpoint = parseNyxDecisionCheckpoint(value);

		if (this.config.checkpoints.some(({ id }) => id === checkpoint.id))
			throw new Error('A decision checkpoint with this id already exists.');

		this.config.checkpoints.push(checkpoint);
		this.config.activeCheckpointId = checkpoint.id;
		this.persist();
	}

	addMethod(value: NyxCognitiveMethod): void {
		if (this.config.methods.length >= NYX_COGNITIVE_METHOD_LIMIT)
			throw new Error(`A maximum of ${NYX_COGNITIVE_METHOD_LIMIT} cognitive methods is supported.`);

		const method = parseNyxCognitiveMethod(value);

		if (this.config.methods.some(({ id }) => id === method.id))
			throw new Error('A cognitive method with this id already exists.');

		method.priority = this.config.methods.length;
		this.config.methods.push(method);
		this.persist();
	}

	initialize(): void {
		if (this.initialized || !browser) return;

		try {
			const stored = localStorage.getItem(NYX_COGNITIVE_LOCALSTORAGE_KEY);

			if (stored) this.config = parseNyxCognitiveConfig(JSON.parse(stored));
		} catch (error) {
			console.error('Failed to load NYX cognitive configuration:', error);
			this.config = createDefaultNyxCognitiveConfig();
		}

		this.initialized = true;
	}

	moveMethod(id: string, offset: -1 | 1): void {
		const index = this.config.methods.findIndex((method) => method.id === id);
		const target = index + offset;

		if (index < 0 || target < 0 || target >= this.config.methods.length) return;

		[this.config.methods[index], this.config.methods[target]] = [
			this.config.methods[target],
			this.config.methods[index]
		];
		this.config.methods.forEach((method, priority) => (method.priority = priority));
		this.persist();
	}

	removeCheckpoint(id: string): void {
		this.config.checkpoints = this.config.checkpoints.filter((checkpoint) => checkpoint.id !== id);

		if (this.config.activeCheckpointId === id) this.config.activeCheckpointId = null;

		this.persist();
	}

	removeMethod(id: string): void {
		this.config.methods = this.config.methods.filter((method) => method.id !== id);
		this.config.methods.forEach((method, priority) => (method.priority = priority));

		if (this.config.routing.fallbackMethodId === id) this.config.routing.fallbackMethodId = null;

		this.persist();
	}

	replaceConfig(value: NyxCognitiveConfig): void {
		this.config = parseNyxCognitiveConfig(value);
		this.persist();
	}

	selectCheckpoint(id: string | null): void {
		if (id !== null && !this.config.checkpoints.some((checkpoint) => checkpoint.id === id)) return;

		this.config.activeCheckpointId = id;
		this.persist();
	}

	setRouting(value: NyxRoutingConfig): void {
		const routing = parseNyxRoutingConfig(value);

		if (
			routing.fallbackMethodId !== null &&
			!this.config.methods.some(({ id }) => id === routing.fallbackMethodId)
		)
			throw new Error('Fallback method must reference a registered cognitive method.');

		this.config.routing = routing;
		this.persist();
	}

	toggleMethod(id: string): void {
		const method = this.config.methods.find((entry) => entry.id === id);

		if (!method) return;

		method.enabled = !method.enabled;
		this.persist();
	}

	updateMethodThreshold(id: string, value: number | null): void {
		const method = this.config.methods.find((entry) => entry.id === id);

		if (!method) return;

		const parsed = parseNyxCognitiveMethod({ ...method, threshold: value });

		method.threshold = parsed.threshold;
		this.persist();
	}

	private persist(): void {
		if (!browser) return;

		try {
			localStorage.setItem(NYX_COGNITIVE_LOCALSTORAGE_KEY, JSON.stringify(this.config));
		} catch (error) {
			console.error('Failed to persist NYX cognitive configuration:', error);
		}
	}
}

export const nyxCognitiveStore = new NyxCognitiveStore();
