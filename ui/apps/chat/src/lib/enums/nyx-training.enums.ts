export enum NyxDatasetFormat {
	CSV = 'csv',
	DIRECTORY = 'directory',
	JSON = 'json',
	JSONL = 'jsonl',
	PARQUET = 'parquet'
}

export enum NyxTrainingResourceStatus {
	CONFIGURED = 'configured',
	MISSING = 'missing',
	VALIDATED = 'validated'
}

export enum NyxTrainingJobStatus {
	CANCELLED = 'cancelled',
	COMPLETED = 'completed',
	DRAFT = 'draft',
	FAILED = 'failed',
	QUEUED = 'queued',
	RUNNING = 'running'
}
