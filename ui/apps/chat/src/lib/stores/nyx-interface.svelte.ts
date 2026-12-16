import { browser } from '$app/env';

export type NyxInterfaceMode = 'native' | 'nyx';

export type NyxSection =
	| 'foundation'
	| 'models'
	| 'cognition'
	| 'training'
	| 'evaluation'
	| 'runtime';

export type NyxWorkspaceView = 'chat' | NyxSection;

const NYX_INTERFACE_LOCALSTORAGE_KEY = 'nyx-interface-state-v1';
const NYX_VIEWS: readonly NyxWorkspaceView[] = [
	'chat',
	'foundation',
	'models',
	'cognition',
	'training',
	'evaluation',
	'runtime'
];

/**
 * Application-level interface mode. Independent of the selected operating profile.
 * Persisted in localStorage; every storage access is guarded for SSR.
 */
class NyxInterfaceStore {
	initialized = $state(false);
	mode = $state<NyxInterfaceMode>('native');
	view = $state<NyxWorkspaceView>('chat');

	get isNyx(): boolean {
		return this.mode === 'nyx';
	}

	activate(): void {
		this.mode = 'nyx';
		this.persist();
	}

	initialize(): void {
		if (this.initialized || !browser) return;

		try {
			const stored = localStorage.getItem(NYX_INTERFACE_LOCALSTORAGE_KEY);

			if (stored) {
				const parsed: unknown = JSON.parse(stored);

				if (parsed && typeof parsed === 'object') {
					const { mode, view } = parsed as { mode?: unknown; view?: unknown };

					if (mode === 'native' || mode === 'nyx') this.mode = mode;

					if (typeof view === 'string' && NYX_VIEWS.includes(view as NyxWorkspaceView))
						this.view = view as NyxWorkspaceView;
				}
			}
		} catch (error) {
			console.error('Failed to load NYX interface state:', error);
		}

		this.initialized = true;
	}

	returnToNative(): void {
		this.mode = 'native';
		this.view = 'chat';
		this.persist();
	}

	setView(view: NyxWorkspaceView): void {
		if (this.view === view) return;

		this.view = view;
		this.persist();
	}

	private persist(): void {
		if (!browser) return;

		try {
			localStorage.setItem(
				NYX_INTERFACE_LOCALSTORAGE_KEY,
				JSON.stringify({ mode: this.mode, view: this.view })
			);
		} catch (error) {
			console.error('Failed to persist NYX interface state:', error);
		}
	}
}

export const nyxInterfaceStore = new NyxInterfaceStore();
