import {
	NYX_NATIVE_PROFILE_ID,
	NYX_PROFILE_PROMPT_MAX_CHARS,
	NYX_WORKSTATION_SCHEMA
} from '#lib/constants/index.ts';
import {
	createDefaultNyxWorkstationConfig,
	parseNyxOperatingProfile,
	parseNyxWorkstationConfig,
	readNyxPromptFile
} from '#lib/utils/nyx-workstation.ts';
import { describe, expect, it } from 'vitest';

function profile(overrides: Record<string, unknown> = {}) {
	const timestamp = '2026-12-16T18:00:00.000Z';

	return {
		createdAt: timestamp,
		description: 'Imported prompt',
		id: 'profile-1',
		name: 'NYX v3.1',
		prompt: 'Operate as NYX.',
		source: { fileName: 'NYX.md', kind: 'file' },
		updatedAt: timestamp,
		...overrides
	};
}

describe('NYX workstation configuration', () => {
	it('starts with a native profile that adds no system prompt', () => {
		const config = createDefaultNyxWorkstationConfig();

		expect(config.schema).toBe(NYX_WORKSTATION_SCHEMA);
		expect(config.activeProfileId).toBe(NYX_NATIVE_PROFILE_ID);
		expect(config.profiles).toHaveLength(1);
		expect(config.profiles[0].prompt).toBe('');
	});

	it('parses an imported operating profile without changing its prompt', () => {
		const parsed = parseNyxOperatingProfile(profile());

		expect(parsed.name).toBe('NYX v3.1');
		expect(parsed.prompt).toBe('Operate as NYX.');
		expect(parsed.source).toEqual({ fileName: 'NYX.md', kind: 'file' });
	});

	it('adds the reserved native profile when an imported config omits it', () => {
		const parsed = parseNyxWorkstationConfig({
			activeProfileId: 'profile-1',
			profiles: [profile()],
			schema: NYX_WORKSTATION_SCHEMA
		});

		expect(parsed.activeProfileId).toBe('profile-1');
		expect(parsed.profiles.map((entry) => entry.id)).toEqual([NYX_NATIVE_PROFILE_ID, 'profile-1']);
	});

	it('rejects duplicate profile ids', () => {
		expect(() =>
			parseNyxWorkstationConfig({
				activeProfileId: 'profile-1',
				profiles: [profile(), profile()],
				schema: NYX_WORKSTATION_SCHEMA
			})
		).toThrow('Operating profile ids must be unique.');
	});

	it('rejects prompts above the configured character limit', () => {
		expect(() =>
			parseNyxOperatingProfile(profile({ prompt: 'x'.repeat(NYX_PROFILE_PROMPT_MAX_CHARS + 1) }))
		).toThrow('Invalid operating profile prompt.');
	});

	it('reads a plain text operating prompt file', async () => {
		const file = new File(['# NYX\n\nOperating contract'], 'NYX.md', {
			type: 'text/markdown'
		});

		await expect(readNyxPromptFile(file)).resolves.toBe('# NYX\n\nOperating contract');
	});
});
