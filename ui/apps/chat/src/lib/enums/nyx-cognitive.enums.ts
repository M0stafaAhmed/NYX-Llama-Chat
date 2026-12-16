export enum NyxDecisionCheckpointStatus {
	CONFIGURED = 'configured',
	INCOMPATIBLE = 'incompatible',
	MISSING = 'missing',
	VALIDATED = 'validated'
}

export enum NyxCognitiveMethodStatus {
	CONFIGURED = 'configured',
	UNAVAILABLE = 'unavailable',
	VERIFIED = 'verified'
}

export enum NyxTieBreak {
	PRIORITY = 'priority',
	SCORE = 'score',
	STABLE_ID = 'stable-id'
}
