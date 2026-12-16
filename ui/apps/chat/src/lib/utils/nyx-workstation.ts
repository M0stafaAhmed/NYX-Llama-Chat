import {
	NYX_NATIVE_PROFILE_ID,
	NYX_OPERATING_PROFILE_LIMIT,
	NYX_PROFILE_DESCRIPTION_MAX_CHARS,
	NYX_PROFILE_FILE_MAX_BYTES,
	NYX_PROFILE_NAME_MAX_CHARS,
	NYX_PROFILE_PROMPT_MAX_CHARS,
	NYX_WORKSTATION_SCHEMA
} from '#lib/constants/index.ts';
import type {
	NyxOperatingProfile,
	NyxOperatingProfileSource,
	NyxWorkstationConfig
} from '#lib/types/index.ts';

function asRecord(value: unknown, message: string): Record<string, unknown> {
	if (typeof value !== 'object' || value === null || Array.isArray(value)) throw new Error(message);

	return value as Record<string, unknown>;
}

function boundedString(value: unknown, field: string, maxChars: number): string {
	if (typeof value !== 'string' || value.length > maxChars)
		throw new Error(`Invalid operating profile ${field}.`);

	return value;
}

function parseSource(value: unknown): NyxOperatingProfileSource {
	const source = asRecord(value, 'Invalid operating profile source.');

	if (source.kind === 'native') return { kind: 'native' };

	if (source.kind === 'manual') return { kind: 'manual' };

	if (source.kind === 'file') {
		return {
			fileName: boundedString(source.fileName, 'source file name', NYX_PROFILE_NAME_MAX_CHARS),
			kind: 'file'
		};
	}

	throw new Error('Invalid operating profile source.');
}

function parseTimestamp(value: unknown): string {
	const timestamp = boundedString(value, 'timestamp', 40);

	if (!Number.isFinite(Date.parse(timestamp)))
		throw new Error('Invalid operating profile timestamp.');

	return timestamp;
}

export function createNativeNyxProfile(): NyxOperatingProfile {
	const timestamp = new Date(0).toISOString();

	return {
		createdAt: timestamp,
		description: 'Use Llama Chat without an additional NYX operating prompt.',
		id: NYX_NATIVE_PROFILE_ID,
		name: 'Native Llama Chat',
		prompt: '',
		source: { kind: 'native' },
		updatedAt: timestamp
	};
}

export function createDefaultNyxWorkstationConfig(): NyxWorkstationConfig {
	return {
		activeProfileId: NYX_NATIVE_PROFILE_ID,
		profiles: [createNativeNyxProfile()],
		schema: NYX_WORKSTATION_SCHEMA
	};
}

export function parseNyxOperatingProfile(value: unknown): NyxOperatingProfile {
	const profile = asRecord(value, 'Invalid operating profile.');
	const id = boundedString(profile.id, 'id', 80).trim();
	const name = boundedString(profile.name, 'name', NYX_PROFILE_NAME_MAX_CHARS).trim();

	if (!id || !name) throw new Error('Operating profile id and name are required.');

	const parsed: NyxOperatingProfile = {
		createdAt: parseTimestamp(profile.createdAt),
		description: boundedString(
			profile.description,
			'description',
			NYX_PROFILE_DESCRIPTION_MAX_CHARS
		),
		id,
		name,
		prompt: boundedString(profile.prompt, 'prompt', NYX_PROFILE_PROMPT_MAX_CHARS),
		source: parseSource(profile.source),
		updatedAt: parseTimestamp(profile.updatedAt)
	};

	if (parsed.id === NYX_NATIVE_PROFILE_ID && parsed.source.kind !== 'native')
		throw new Error('The native operating profile is reserved.');

	return parsed;
}

export function parseNyxWorkstationConfig(value: unknown): NyxWorkstationConfig {
	const config = asRecord(value, 'Invalid NYX workstation configuration.');

	if (config.schema !== NYX_WORKSTATION_SCHEMA)
		throw new Error(`Unsupported NYX workstation schema. Expected ${NYX_WORKSTATION_SCHEMA}.`);

	if (!Array.isArray(config.profiles) || config.profiles.length > NYX_OPERATING_PROFILE_LIMIT)
		throw new Error('Invalid NYX operating profile list.');

	const profiles = config.profiles.map(parseNyxOperatingProfile);
	const profileIds = new Set(profiles.map((profile) => profile.id));

	if (profileIds.size !== profiles.length) throw new Error('Operating profile ids must be unique.');

	if (!profileIds.has(NYX_NATIVE_PROFILE_ID)) profiles.unshift(createNativeNyxProfile());

	const activeProfileId = boundedString(config.activeProfileId, 'active profile id', 80);

	return {
		activeProfileId: profileIds.has(activeProfileId) ? activeProfileId : NYX_NATIVE_PROFILE_ID,
		profiles,
		schema: NYX_WORKSTATION_SCHEMA
	};
}

export async function readNyxPromptFile(file: File): Promise<string> {
	if (file.size > NYX_PROFILE_FILE_MAX_BYTES)
		throw new Error('Operating prompt files must be 512 KiB or smaller.');

	const prompt = await file.text();

	if (!prompt.trim()) throw new Error('The operating prompt file is empty.');

	if (prompt.length > NYX_PROFILE_PROMPT_MAX_CHARS)
		throw new Error('The operating prompt exceeds the supported character limit.');

	return prompt;
}
