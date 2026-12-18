// Beta channel. A beta is a GitHub release marked as pre-release, with an ordinary version number.
// Stable users ask GitHub for releases/latest, which never returns a pre-release. Beta users ask for the
// whole list and take the highest number, beta or stable: a stable release numbered higher than their
// beta brings them back to stable, and the beta switch turns itself off then.
// The Mac app has its own switch in its menu (it installs updates itself); this one is for the browser.

/** Set to 'beta' when building a beta, so the version in the header says so. */
export const RELEASE_CHANNEL: 'stable' | 'beta' = 'stable';

export const BETA_UPDATES_KEY = 'reco-beta-updates-v1';
/** The last beta version this browser ran: a higher stable version than this one ends the beta. */
export const LAST_BETA_KEY = 'reco-last-beta-version-v1';

export type GithubRelease = { tag_name?: string; html_url?: string; prerelease?: boolean; draft?: boolean };

// Splits a version string like "v0.12.13" or "0.12.13" into [0, 12, 13]. A
// non-numeric component falls back to 0 rather than throwing.
function parseVersionComponents(raw: string): number[] {
  const withoutPrefix = raw.replace(/^v\.?/i, '');
  return withoutPrefix.split('.').map((part) => Number.parseInt(part, 10) || 0);
}

// True when `remote` denotes a strictly newer version than `local`, comparing
// major/minor/patch (and beyond) component by component. A missing trailing
// component is treated as 0, so "0.13" counts as newer than "0.12.9".
export function isNewerVersion(remote: string, local: string): boolean {
  const remoteParts = parseVersionComponents(remote);
  const localParts = parseVersionComponents(local);
  const length = Math.max(remoteParts.length, localParts.length);
  for (let index = 0; index < length; index += 1) {
    const remoteValue = remoteParts[index] ?? 0;
    const localValue = localParts[index] ?? 0;
    if (remoteValue !== localValue) return remoteValue > localValue;
  }
  return false;
}

export const versionOf = (tag: string) => tag.replace(/^v\.?/i, '');

/** The release a user of this channel should get: the highest number, pre-releases only for beta users. */
export function pickRelease(releases: GithubRelease[], beta: boolean): GithubRelease | null {
  let best: GithubRelease | null = null;
  for (const release of releases) {
    if (!release.tag_name || release.draft || (release.prerelease && !beta)) continue;
    if (!best || isNewerVersion(versionOf(release.tag_name), versionOf(best.tag_name ?? '0'))) best = release;
  }
  return best;
}

/** True when this stable version is newer than the beta last run here: the beta is over. */
export function betaIsOver(current: string, channel: 'stable' | 'beta', lastBeta: string | null): boolean {
  return channel === 'stable' && !!lastBeta && isNewerVersion(current, lastBeta);
}

export type ChannelLanguage = 'de' | 'en' | 'es' | 'fr';
export const channelText: Record<ChannelLanguage, { beta: string; badge: string; on: string; off: string; confirm: string; offNote: string; backToStable: (version: string) => string; available: (version: string) => string }> = {
  de: {
    beta: 'Beta', badge: 'Beta: work in progress',
    on: 'Beta-Versionen erhalten ist an. Klicken schaltet es aus.', off: 'Auch Beta-Versionen angeboten bekommen.',
    confirm: 'Beta-Versionen sind work in progress: Funktionen können unfertig sein, sich noch ändern oder wieder verschwinden. Sichere deine Projekte, bevor du eine Beta installierst.\n\nWenn eine neue reguläre Version mit höherer Nummer erscheint, bekommst du sie und gehst damit automatisch zurück zur regulären Version.\n\nBeta-Versionen erhalten?',
    offNote: 'Beta ist aus. Du behältst deine jetzige Version, bis eine reguläre Version mit höherer Nummer erscheint.',
    backToStable: (version) => `Du nutzt jetzt die reguläre Version ${version}. Beta-Versionen erhalten wurde ausgeschaltet.`,
    available: (version) => `Neue Beta-Version ${version} verfügbar (work in progress).`,
  },
  en: {
    beta: 'Beta', badge: 'Beta: work in progress',
    on: 'Receiving beta versions is on. Click to turn it off.', off: 'Also be offered beta versions.',
    confirm: 'Beta versions are work in progress: features may be unfinished, may still change or may disappear again. Back up your projects before installing a beta.\n\nWhen a new regular version with a higher number comes out, you get it and return to the regular version automatically.\n\nReceive beta versions?',
    offNote: 'Beta is off. You keep your current version until a regular version with a higher number comes out.',
    backToStable: (version) => `You are now on the regular version ${version}. Receiving beta versions was turned off.`,
    available: (version) => `New beta version ${version} available (work in progress).`,
  },
  es: {
    beta: 'Beta', badge: 'Beta: trabajo en curso',
    on: 'Recibir versiones beta está activado. Haz clic para desactivarlo.', off: 'Recibir también versiones beta.',
    confirm: 'Las versiones beta son trabajo en curso: las funciones pueden estar sin terminar, cambiar o desaparecer. Haz una copia de tus proyectos antes de instalar una beta.\n\nCuando salga una versión normal con un número mayor, la recibirás y volverás automáticamente a la versión normal.\n\n¿Recibir versiones beta?',
    offNote: 'Beta desactivada. Conservas tu versión actual hasta que salga una versión normal con un número mayor.',
    backToStable: (version) => `Ahora usas la versión normal ${version}. Se ha desactivado recibir versiones beta.`,
    available: (version) => `Nueva versión beta ${version} disponible (trabajo en curso).`,
  },
  fr: {
    beta: 'Bêta', badge: 'Bêta : travail en cours',
    on: 'Recevoir les versions bêta est activé. Cliquez pour le désactiver.', off: 'Recevoir aussi les versions bêta.',
    confirm: 'Les versions bêta sont un travail en cours : des fonctions peuvent être inachevées, changer ou disparaître. Sauvegardez vos projets avant d’installer une bêta.\n\nQuand une nouvelle version normale avec un numéro plus élevé paraît, vous la recevez et revenez automatiquement à la version normale.\n\nRecevoir les versions bêta ?',
    offNote: 'Bêta désactivée. Vous gardez votre version actuelle jusqu’à ce qu’une version normale avec un numéro plus élevé paraisse.',
    backToStable: (version) => `Vous utilisez maintenant la version normale ${version}. Recevoir les versions bêta a été désactivé.`,
    available: (version) => `Nouvelle version bêta ${version} disponible (travail en cours).`,
  },
};
