import type {
	NyxCognitiveMethodStatus,
	NyxDecisionCheckpointStatus,
	NyxTieBreak
} from '#lib/enums/index.ts';

export interface NyxDecisionCheckpoint {
	architecture: string;
	createdAt: string;
	description: string;
	id: string;
	metrics: Record<string, number>;
	name: string;
	path: string;
	status: NyxDecisionCheckpointStatus;
	updatedAt: string;
	version: string;
}

export interface NyxCognitiveMethod {
	enabled: boolean;
	id: string;
	name: string;
	priority: number;
	status: NyxCognitiveMethodStatus;
	threshold: number | null;
}

export interface NyxRoutingConfig {
	abstentionThreshold: number;
	confidenceThreshold: number;
	fallbackMethodId: string | null;
	maxSelectedMethods: number;
	tieBreak: NyxTieBreak;
}

export interface NyxCognitiveConfig {
	activeCheckpointId: string | null;
	checkpoints: NyxDecisionCheckpoint[];
	methods: NyxCognitiveMethod[];
	routing: NyxRoutingConfig;
	schema: 'nyx.cognitive.v1';
}
