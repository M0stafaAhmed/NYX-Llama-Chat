export type NyxResourceStatus = 'available' | 'unverified' | 'missing' | 'incompatible';

export interface NyxCheckpointMetrics {
	[key: string]: number;
}

export interface NyxCheckpoint {
	architecture: string;
	createdAt: string;
	description: string;
	id: string;
	metrics: NyxCheckpointMetrics;
	name: string;
	path: string;
	quantization: string;
	status: NyxResourceStatus;
	updatedAt: string;
}

export type NyxKnowledgeSourceKind = 'file' | 'directory' | 'manifest';

export interface NyxKnowledgeSource {
	createdAt: string;
	description: string;
	enabled: boolean;
	id: string;
	kind: NyxKnowledgeSourceKind;
	name: string;
	path: string;
	status: Exclude<NyxResourceStatus, 'incompatible'>;
	updatedAt: string;
}

export interface NyxModelKnowledgeConfig {
	activeCheckpointId: string | null;
	checkpoints: NyxCheckpoint[];
	knowledgeSources: NyxKnowledgeSource[];
	schema: 'nyx.modelKnowledge.v1';
}
