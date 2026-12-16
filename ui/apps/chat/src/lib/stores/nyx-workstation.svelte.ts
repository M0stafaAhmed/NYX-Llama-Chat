import {
	NYX_NATIVE_PROFILE_ID,
	NYX_OPERATING_PROFILE_LIMIT,
	NYX_WORKSTATION_LOCALSTORAGE_KEY
} from '#lib/constants/index.ts';
import type { NyxOperatingProfile, NyxWorkstationConfig } from '#lib/types/index.ts';
import {
	createDefaultNyxWorkstationConfig,
	parseNyxOperatingProfile,
	parseNyxWorkstationConfig
} from '#lib/utils/nyx-workstation.ts';
import { browser } from '$app/env';

class NyxWorkstationStore {
	config = $state<NyxWorkstationConfig>(createDefaultNyxWorkstationConfig());
	initialized = $state(false);

	get activeProfile(): NyxOperatingProfile {
		return (
			this.config.profiles.find((profile) => profile.id === this.config.activeProfileId) ??
			this.config.profiles[0]
		);
	}

	addProfile(profile: NyxOperatingProfile): void {
		if (this.config.profiles.length >= NYX_OPERATING_PROFILE_LIMIT)
			throw new Error(
				`A maximum of ${NYX_OPERATING_PROFILE_LIMIT} operating profiles is supported.`
			);

		const parsed = parseNyxOperatingProfile(profile);

		if (this.config.profiles.some((current) => current.id === parsed.id))
			throw new Error('An operating profile with this id already exists.');

		this.config.profiles.push(parsed);
		this.config.activeProfileId = parsed.id;
		this.persist();
	}

	deleteProfile(id: string): void {
		if (id === NYX_NATIVE_PROFILE_ID) return;

		const next = this.config.profiles.filter((profile) => profile.id !== id);

		if (next.length === this.config.profiles.length) return;

		this.config.profiles = next;

		if (this.config.activeProfileId === id) this.config.activeProfileId = NYX_NATIVE_PROFILE_ID;

		this.persist();
	}

	initialize(): void {
		if (this.initialized || !browser) return;

		try {
			const stored = localStorage.getItem(NYX_WORKSTATION_LOCALSTORAGE_KEY);

			if (stored) this.config = parseNyxWorkstationConfig(JSON.parse(stored));
		} catch (error) {
			console.error('Failed to load NYX workstation configuration:', error);
			this.config = createDefaultNyxWorkstationConfig();
		}

		this.initialized = true;
	}

	replaceConfig(config: NyxWorkstationConfig): void {
		this.config = parseNyxWorkstationConfig(config);
		this.persist();
	}

	selectProfile(id: string): void {
		if (!this.config.profiles.some((profile) => profile.id === id)) return;

		this.config.activeProfileId = id;
		this.persist();
	}

	updateProfile(profile: NyxOperatingProfile): void {
		if (profile.id === NYX_NATIVE_PROFILE_ID) return;

		const parsed = parseNyxOperatingProfile(profile);
		const index = this.config.profiles.findIndex((current) => current.id === parsed.id);

		if (index === -1) throw new Error('Operating profile not found.');

		this.config.profiles[index] = parsed;
		this.persist();
	}

	private persist(): void {
		if (!browser) return;

		try {
			localStorage.setItem(NYX_WORKSTATION_LOCALSTORAGE_KEY, JSON.stringify(this.config));
		} catch (error) {
			console.error('Failed to persist NYX workstation configuration:', error);
		}
	}
}

export const nyxWorkstationStore = new NyxWorkstationStore();
