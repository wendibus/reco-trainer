import { useEffect, useMemo, useRef, useState } from 'react';
import type { BallTrackingProps } from './BallTrackingPlayer';
import type { Language } from './useTrainer';

type Camera = 'left' | 'right';
type Part = Camera | 'calibration';
type State = 'tracking' | 'holding' | 'lost';
/** A find in one camera's picture: centre and size as shares of the picture (0..1). */
type Find = { camera: Camera; x: number; y: number; width: number; height: number; confidence: number };
type Followed = { name: string; package: string; players: boolean; steps: { state: State; ball: Find | null }[]; others: Find[][]; counts: Record<State, number> };
type Result = { id: string; videos: Record<Camera, string>; fps: number; start: number; count: number; offset: number; soundOffset?: number | null; sizes: Record<Camera, [number, number]>; models: Followed[] };
type Info = { files: Partial<Record<Part, { name: string; found: boolean }>>; offset: number | null; field: boolean | null; duration: number | null; result: Result | null; ball: boolean };

const text = {
  de: {
    title: 'Ball-Tracking wie in Reco', intro: 'Sieh dir an, was Reco mit deinem Modell sehen wird. Jede Kamera wird einzeln durchsucht, und es gelten dieselben Regeln wie in Reco.',
    one: 'Ein Modell', oneHint: 'Nur ein Modell laufen lassen.', two: 'Zwei vergleichen', twoHint: 'Zwei Modelle auf denselben Bildern laufen lassen.',
    files: 'Welche Dateien?', which: 'Welcher Ausschnitt?', who: 'Welches Modell?', whoTwo: 'Welche Modelle?', sectionHint: 'Schieb den Regler, bis du die Szene siehst.', until: 'Bis', untilHint: 'Wo der Ausschnitt endet. Höchstens fünf Minuten.', from: 'Von', fromHint: 'Wo der Ausschnitt beginnt, zum Beispiel 25:00.', tooLong: 'Das Ende muss nach dem Anfang liegen, höchstens fünf Minuten später.', sync: 'Beide Bilder zeigen denselben Moment? Wenn nicht, stimmt der Versatz nicht.', better: (letter: string) => `${letter} hält den Ball länger`, equal: 'Beide gleich lang am Ball', both: 'Beide', onlyOne: (letter: string) => `Nur ${letter}`, neither: 'Keines', shared: 'Beide Modelle auf denselben Bildern', differ: 'Nächster Unterschied', differHint: 'Zur nächsten Stelle springen, an der nur ein Modell den Ball erkennt oder beide etwas anderes für den Ball halten.', samples: 'Was es für den Ball hielt', samplesHint: (at: string) => `Zu ${at} springen`,
    parts: { left: 'Linke Kamera', right: 'Rechte Kamera', calibration: 'Kalibrierung von Reco' }, none: 'Noch nicht gewählt', gone: 'Liegt nicht mehr am alten Platz', choose: 'Wählen', change: 'Ändern',
    partHints: { left: 'Das Originalvideo der linken Kamera wählen.', right: 'Das Originalvideo der rechten Kamera wählen.', calibration: 'Die JSON-Datei wählen, die Reco beim Kalibrieren des Spiels gespeichert hat.' },
    panorama: 'Ein fertiges Panorama passt hier nicht: Reco sucht den Ball immer in den beiden Kameravideos.', model: 'Modell', modelHint: 'Welches Modell den Ball suchen soll.', active: 'Aktives Modell',
    start: 'Ball verfolgen', startHint: 'Den Ball im gewählten Abschnitt so suchen, wie Reco es tut.', more: 'Einstellungen wie in Reco',
    mode: 'Modus', modeHint: 'Stell hier dasselbe ein wie in Reco.', modes: { players: 'Feld, Modell mit Spielern', field: 'Feld, Modell nur mit Ball', ball: 'Ball' }, every: 'Sucht in jedem', everyHint: 'Reco sucht normalerweise in jedem dritten Bild.', everyN: (n: number) => `${n}. Bild`,
    offset: 'Versatz in Bildern', offsetHint: 'So viele Bilder überspringt Reco in einem der Videos, damit beide zur selben Zeit laufen. Leer heißt: Wert aus der Kalibrierung.',
    sound: (heard: number, used: number) => `Beide Videos laufen nicht gleichzeitig. Dem Ton nach liegen ${Math.abs(heard)} Bilder dazwischen (Versatz ${heard}), benutzt wurde ${used}. Läuft Reco mit diesem Wert, sieht es beide Kameras zu verschiedenen Zeiten.`, soundButton: (heard: number) => `Mit ${heard} ansehen`, soundHint: 'Denselben Abschnitt noch einmal mit diesem Versatz ansehen.',
    noField: 'In der Kalibrierung ist kein Spielfeld eingezeichnet. Reco beachtet deshalb auch, was neben dem Feld ist.',
    states: { tracking: 'Erkannt', holding: 'Gehalten', lost: 'Verloren' }, never: 'Noch nicht gefunden',
    now: { tracking: (share: string) => `Reco folgt dieser Stelle, Sicherheit ${share}.`, holding: 'Das Modell sieht den Ball gerade nicht. Reco bleibt kurz an der letzten Stelle.', lost: 'Reco hat den Ball verloren. Der Ausschnitt zeigt die letzte Stelle.', never: 'Reco hat den Ball in diesem Abschnitt noch nicht gefunden.' },
    others: 'Dünne graue Rahmen sind weitere Funde, die Reco nicht genommen hat.', closeup: 'Ausschnitt um den Ball', timeline: 'Verlauf: klicken, um dorthin zu springen', next: 'Nächste Stelle ohne Ball', nextHint: 'Zur nächsten Stelle springen, an der Reco den Ball verliert.',
    followed: (share: string) => `Ball in ${share} der Zeit erkannt`, check: 'Schau nach, ob der Rahmen wirklich auf dem Ball liegt. Auch ein Schuh zählt als erkannt, wenn das Modell ihn für den Ball hält.', play: 'Abspielen', pause: 'Anhalten', position: 'Stelle im Video',
    improve: 'Verliert das Modell den Ball? Aus kniffligen Bildern lernt es am meisten.', improveButton: 'Knifflige Bilder finden', puck: 'Reco kennt nur Ball und Spieler, keinen Puck.',
  },
  en: {
    title: 'Ball tracking as in Reco', intro: 'See what Reco will see with your model. Each camera is searched by itself, and the same rules apply as in Reco.',
    one: 'One model', oneHint: 'Run one model only.', two: 'Compare two', twoHint: 'Run two models on the same images.',
    files: 'Which files?', which: 'Which section?', who: 'Which model?', whoTwo: 'Which models?', sectionHint: 'Move the slider until you see the scene.', until: 'To', untilHint: 'Where the section ends. Five minutes at most.', from: 'From', fromHint: 'Where the section begins, for example 25:00.', tooLong: 'The end has to be after the beginning, five minutes later at most.', sync: 'Do both pictures show the same moment? If not, the offset is wrong.', better: (letter: string) => `${letter} stays on the ball longer`, equal: 'Both on the ball equally long', both: 'Both', onlyOne: (letter: string) => `Only ${letter}`, neither: 'Neither', shared: 'Both models on the same images', differ: 'Next difference', differHint: 'Jump to the next place where only one model detects the ball, or each takes something else for it.', samples: 'What it took for the ball', samplesHint: (at: string) => `Jump to ${at}`,
    parts: { left: 'Left camera', right: 'Right camera', calibration: 'Reco calibration' }, none: 'Not chosen yet', gone: 'No longer where it was', choose: 'Choose', change: 'Change',
    partHints: { left: 'Choose the original video of the left camera.', right: 'Choose the original video of the right camera.', calibration: 'Choose the JSON file Reco saved when it calibrated the match.' },
    panorama: 'A finished panorama does not fit here: Reco always looks for the ball in the two camera videos.', model: 'Model', modelHint: 'Which model looks for the ball.', active: 'Active model',
    start: 'Follow the ball', startHint: 'Look for the ball in the chosen section the way Reco does.', more: 'Settings as in Reco',
    mode: 'Mode', modeHint: 'Set the same here as in Reco.', modes: { players: 'Field, model with players', field: 'Field, model with ball only', ball: 'Ball' }, every: 'Searches every', everyHint: 'Reco normally searches every third image.', everyN: (n: number) => n === 1 ? 'image' : `${n}${['', '', 'nd', 'rd'][n] ?? 'th'} image`,
    offset: 'Offset in images', offsetHint: 'How many images Reco passes over in one of the videos so that both run at the same time. Empty means the value of the calibration.',
    sound: (heard: number, used: number) => `The two videos do not run at the same time. By the sound they are ${Math.abs(heard)} images apart (offset ${heard}), ${used} was used. With that value Reco sees the two cameras at different times.`, soundButton: (heard: number) => `Watch with ${heard}`, soundHint: 'Look at the same section again with this offset.',
    noField: 'No playing field is drawn in the calibration. Reco therefore also takes notice of what is beside the field.',
    states: { tracking: 'Detected', holding: 'Held', lost: 'Lost' }, never: 'Not found yet',
    now: { tracking: (share: string) => `Reco follows this place, confidence ${share}.`, holding: 'The model does not see the ball right now. Reco stays at the last place for a moment.', lost: 'Reco has lost the ball. The close-up shows the last place.', never: 'Reco has not found the ball in this section yet.' },
    others: 'Thin grey frames are further finds that Reco did not take.', closeup: 'Close-up around the ball', timeline: 'Course: click to jump there', next: 'Next place without ball', nextHint: 'Jump to the next place where Reco loses the ball.',
    followed: (share: string) => `Ball detected ${share} of the time`, check: 'Check that the frame really is on the ball. A shoe counts as detected too if the model takes it for the ball.', play: 'Play', pause: 'Pause', position: 'Position in the video',
    improve: 'Does the model lose the ball? It learns the most from tricky images.', improveButton: 'Find tricky images', puck: 'Reco only knows balls and players, no puck.',
  },
  es: {
    title: 'Seguimiento del balón como en Reco', intro: 'Mira lo que verá Reco con tu modelo. Se busca en cada cámara por separado y valen las mismas reglas que en Reco.',
    one: 'Un modelo', oneHint: 'Ejecutar un solo modelo.', two: 'Comparar dos', twoHint: 'Ejecutar dos modelos con las mismas imágenes.',
    files: '¿Qué archivos?', which: '¿Qué tramo?', who: '¿Qué modelo?', whoTwo: '¿Qué modelos?', sectionHint: 'Mueve el control hasta ver la escena.', until: 'Hasta', untilHint: 'Dónde termina el tramo. Cinco minutos como máximo.', from: 'Desde', fromHint: 'Dónde empieza el tramo, por ejemplo 25:00.', tooLong: 'El final debe ir después del principio, cinco minutos más tarde como máximo.', sync: '¿Muestran las dos imágenes el mismo momento? Si no, el desfase no es correcto.', better: (letter: string) => `${letter} sigue el balón más tiempo`, equal: 'Ambos siguen el balón el mismo tiempo', both: 'Ambos', onlyOne: (letter: string) => `Solo ${letter}`, neither: 'Ninguno', shared: 'Ambos modelos con las mismas imágenes', differ: 'Siguiente diferencia', differHint: 'Ir al siguiente punto en el que solo un modelo detecta el balón o cada uno toma otra cosa por él.', samples: 'Lo que tomó por el balón', samplesHint: (at: string) => `Ir a ${at}`,
    parts: { left: 'Cámara izquierda', right: 'Cámara derecha', calibration: 'Calibración de Reco' }, none: 'Aún sin elegir', gone: 'Ya no está donde estaba', choose: 'Elegir', change: 'Cambiar',
    partHints: { left: 'Elegir el vídeo original de la cámara izquierda.', right: 'Elegir el vídeo original de la cámara derecha.', calibration: 'Elegir el archivo JSON que Reco guardó al calibrar el partido.' },
    panorama: 'Una panorámica terminada no sirve aquí: Reco siempre busca el balón en los dos vídeos de cámara.', model: 'Modelo', modelHint: 'Qué modelo busca el balón.', active: 'Modelo activo',
    start: 'Seguir el balón', startHint: 'Buscar el balón en el tramo elegido como lo hace Reco.', more: 'Ajustes como en Reco',
    mode: 'Modo', modeHint: 'Pon aquí lo mismo que en Reco.', modes: { players: 'Campo, modelo con jugadores', field: 'Campo, modelo solo con balón', ball: 'Balón' }, every: 'Busca cada', everyHint: 'Reco suele buscar en una de cada tres imágenes.', everyN: (n: number) => n === 1 ? 'imagen' : `${n} imágenes`,
    offset: 'Desfase en imágenes', offsetHint: 'Cuántas imágenes salta Reco en uno de los vídeos para que ambos vayan a la vez. Vacío: el valor de la calibración.',
    sound: (heard: number, used: number) => `Los dos vídeos no van a la vez. Según el sonido los separan ${Math.abs(heard)} imágenes (desfase ${heard}); se usó ${used}. Con ese valor, Reco ve las dos cámaras en momentos distintos.`, soundButton: (heard: number) => `Ver con ${heard}`, soundHint: 'Volver a mirar el mismo tramo con este desfase.',
    noField: 'En la calibración no hay ningún campo dibujado. Por eso Reco también tiene en cuenta lo que está fuera del campo.',
    states: { tracking: 'Detectado', holding: 'Mantenido', lost: 'Perdido' }, never: 'Aún no encontrado',
    now: { tracking: (share: string) => `Reco sigue este punto, confianza ${share}.`, holding: 'El modelo no ve el balón ahora. Reco se queda un momento en el último punto.', lost: 'Reco ha perdido el balón. El recorte muestra el último punto.', never: 'Reco aún no ha encontrado el balón en este tramo.' },
    others: 'Los marcos grises finos son otras detecciones que Reco no tomó.', closeup: 'Recorte alrededor del balón', timeline: 'Recorrido: haz clic para ir allí', next: 'Siguiente punto sin balón', nextHint: 'Ir al siguiente punto en el que Reco pierde el balón.',
    followed: (share: string) => `Balón detectado el ${share} del tiempo`, check: 'Comprueba que el marco esté de verdad sobre el balón. Un zapato también cuenta como detectado si el modelo lo toma por el balón.', play: 'Reproducir', pause: 'Pausar', position: 'Posición en el vídeo',
    improve: '¿El modelo pierde el balón? De las imágenes difíciles es de las que más aprende.', improveButton: 'Encontrar imágenes difíciles', puck: 'Reco solo conoce balones y jugadores, no el disco.',
  },
  fr: {
    title: 'Suivi du ballon comme dans Reco', intro: 'Regarde ce que Reco verra avec ton modèle. Chaque caméra est analysée séparément, avec les mêmes règles que dans Reco.',
    one: 'Un modèle', oneHint: 'Lancer un seul modèle.', two: 'En comparer deux', twoHint: 'Lancer deux modèles sur les mêmes images.',
    files: 'Quels fichiers ?', which: 'Quel passage ?', who: 'Quel modèle ?', whoTwo: 'Quels modèles ?', sectionHint: 'Déplace le curseur jusqu’à voir la scène.', until: 'À', untilHint: 'Où finit le passage. Cinq minutes au plus.', from: 'De', fromHint: 'Où commence le passage, par exemple 25:00.', tooLong: 'La fin doit venir après le début, cinq minutes plus tard au plus.', sync: 'Les deux images montrent-elles le même moment ? Sinon, le décalage est faux.', better: (letter: string) => `${letter} suit le ballon plus longtemps`, equal: 'Les deux suivent le ballon aussi longtemps', both: 'Les deux', onlyOne: (letter: string) => `Seul ${letter}`, neither: 'Aucun', shared: 'Les deux modèles sur les mêmes images', differ: 'Prochaine différence', differHint: 'Aller au prochain endroit où un seul modèle détecte le ballon, ou où chacun prend autre chose pour lui.', samples: 'Ce qu’il a pris pour le ballon', samplesHint: (at: string) => `Aller à ${at}`,
    parts: { left: 'Caméra gauche', right: 'Caméra droite', calibration: 'Calibrage de Reco' }, none: 'Pas encore choisi', gone: 'N’est plus à sa place', choose: 'Choisir', change: 'Changer',
    partHints: { left: 'Choisir la vidéo originale de la caméra gauche.', right: 'Choisir la vidéo originale de la caméra droite.', calibration: 'Choisir le fichier JSON que Reco a enregistré en calibrant le match.' },
    panorama: 'Un panorama terminé ne convient pas ici : Reco cherche toujours le ballon dans les deux vidéos de caméra.', model: 'Modèle', modelHint: 'Quel modèle cherche le ballon.', active: 'Modèle actif',
    start: 'Suivre le ballon', startHint: 'Chercher le ballon dans le passage choisi comme le fait Reco.', more: 'Réglages comme dans Reco',
    mode: 'Mode', modeHint: 'Règle ici la même chose que dans Reco.', modes: { players: 'Terrain, modèle avec joueurs', field: 'Terrain, modèle avec ballon seul', ball: 'Ballon' }, every: 'Cherche toutes les', everyHint: 'Reco cherche normalement dans une image sur trois.', everyN: (n: number) => n === 1 ? 'images' : `${n} images`,
    offset: 'Décalage en images', offsetHint: 'Combien d’images Reco saute dans l’une des vidéos pour que les deux avancent ensemble. Vide : la valeur du calibrage.',
    sound: (heard: number, used: number) => `Les deux vidéos ne sont pas synchrones. D’après le son, ${Math.abs(heard)} images les séparent (décalage ${heard}) ; la valeur utilisée est ${used}. Avec elle, Reco voit les deux caméras à des moments différents.`, soundButton: (heard: number) => `Regarder avec ${heard}`, soundHint: 'Regarder le même passage avec ce décalage.',
    noField: 'Aucun terrain n’est dessiné dans le calibrage. Reco tient donc aussi compte de ce qui est à côté du terrain.',
    states: { tracking: 'Détecté', holding: 'Maintenu', lost: 'Perdu' }, never: 'Pas encore trouvé',
    now: { tracking: (share: string) => `Reco suit cet endroit, confiance ${share}.`, holding: 'Le modèle ne voit pas le ballon en ce moment. Reco reste un instant au dernier endroit.', lost: 'Reco a perdu le ballon. Le gros plan montre le dernier endroit.', never: 'Reco n’a pas encore trouvé le ballon dans ce passage.' },
    others: 'Les fins cadres gris sont d’autres détections que Reco n’a pas retenues.', closeup: 'Gros plan autour du ballon', timeline: 'Déroulement : clique pour y aller', next: 'Prochain endroit sans ballon', nextHint: 'Aller au prochain endroit où Reco perd le ballon.',
    followed: (share: string) => `Ballon détecté ${share} du temps`, check: 'Vérifie que le cadre est bien sur le ballon. Une chaussure compte aussi comme détectée si le modèle la prend pour le ballon.', play: 'Lire', pause: 'Pause', position: 'Position dans la vidéo',
    improve: 'Le modèle perd le ballon ? C’est des images difficiles qu’il apprend le plus.', improveButton: 'Trouver les images difficiles', puck: 'Reco ne connaît que le ballon et les joueurs, pas le palet.',
  },
} satisfies Record<Language, unknown>;
type Words = (typeof text)[Language];

/** The other tab in the old interface. */
export const singleVideoText: Record<Language, { title: string; hint: string; recoHint: string }> = {
  de: { title: 'Einzelnes Video', hint: 'Die bisherige Simulation mit einem Video. Sie rechnet nicht wie Reco.', recoHint: 'Linkes und rechtes Kameravideo so durchsuchen, wie Reco es tut.' },
  en: { title: 'Single video', hint: 'The earlier simulation with one video. It does not work like Reco.', recoHint: 'Search the left and right camera video the way Reco does.' },
  es: { title: 'Un solo vídeo', hint: 'La simulación anterior con un vídeo. No funciona como Reco.', recoHint: 'Buscar en los vídeos de las cámaras izquierda y derecha como lo hace Reco.' },
  fr: { title: 'Une seule vidéo', hint: 'L’ancienne simulation avec une vidéo. Elle ne fonctionne pas comme Reco.', recoHint: 'Chercher dans les vidéos des caméras gauche et droite comme le fait Reco.' },
};

export const recoViewTitle = (language: Language) => text[language].title;

const CAMERAS: Camera[] = ['left', 'right'];
const PARTS: Part[] = ['left', 'right', 'calibration'];
const STATES: State[] = ['tracking', 'holding', 'lost'];
const LONGEST = 300;
const MODES = ['players', 'field', 'ball'] as const;
const color: Record<State, string> = { tracking: '#2fae6b', holding: '#f4b90a', lost: '#d9301c' };
const look: Record<State, string> = { tracking: 'detected', holding: 'guessed', lost: 'lost' };
const clock = (seconds: number) => { const whole = Math.max(0, Math.floor(seconds)); return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, '0')}`; };
/** "25:00", "1:02:10" or "90" in seconds; null when it is none of these. */
const readClock = (value: string) => /^\d+(:\d{1,2}){0,2}$/.test(value.trim()) ? value.trim().split(':').reduce((sum, part) => sum * 60 + Number(part), 0) : null;
const percent = (value: number) => `${Math.round(value * 100)} %`;

/** Follow the ball by the rules of the Reco app, in the two camera videos (reco_view.py). */
export default function RecoView({ language, api, busy, models = [], projectKey, post, onHardCases }: BallTrackingProps & { onHardCases?: () => void }) {
  const s = text[language];
  const [info, setInfo] = useState<Info | null>(null);
  const [error, setError] = useState('');
  const [picking, setPicking] = useState(false);
  const [two, setTwo] = useState(false);
  const [chosen, setChosen] = useState(['', '']);
  const [from, setFrom] = useState('0:00');
  const [until, setUntil] = useState('0:25');
  const [mode, setMode] = useState<(typeof MODES)[number]>('players');
  const [every, setEvery] = useState(3);
  const [offset, setOffset] = useState('');
  const [index, setIndex] = useState(0);
  const [playing, setPlaying] = useState(false);

  // Loaded when the view opens and again when a job ends.
  useEffect(() => {
    if (!projectKey || busy) return;
    let active = true;
    post('/api/reco-view').then((result) => { if (active) setInfo(result as Info); }, (failure) => { if (active) setError(String(failure)); });
    return () => { active = false; };
  }, [projectKey, busy]);
  const result = info?.result ?? null;
  useEffect(() => { setIndex(0); setPlaying(false); }, [result?.id]);
  useEffect(() => {
    if (!playing || !result) return;
    const timer = window.setInterval(() => setIndex((at) => (at + 1) % result.count), 1000 / result.fps);
    return () => window.clearInterval(timer);
  }, [playing, result]);

  const begin = readClock(from), end = readClock(until);
  const valid = begin !== null && end !== null && end > begin && end - begin <= LONGEST && (!info?.duration || end <= info.duration);
  const shift = /^-?\d+$/.test(offset.trim()) ? Number(offset) : info?.offset ?? 0;
  // The preview follows a moment later: every picture is read from the video.
  const [shownAt, setShownAt] = useState(0);
  useEffect(() => { if (begin === null) return; const timer = window.setTimeout(() => setShownAt(begin), 350); return () => window.clearTimeout(timer); }, [begin]);
  const moveTo = (seconds: number) => { const long = valid ? end! - begin! : 25; const at = Math.max(0, Math.min(seconds, (info?.duration ?? Infinity) - long)); setFrom(clock(at)); setUntil(clock(at + long)); };

  const pick = async (part: Part) => {
    setPicking(true); setError('');
    try { setInfo(await post('/api/reco-view/pick', { part }) as Info); } catch (failure) { setError(failure instanceof Error ? failure.message : String(failure)); } finally { setPicking(false); }
  };
  const run = async (value = offset, again?: Result) => {
    setError('');
    const number = value.trim() === '' ? null : Number(value);
    try { await post('/api/reco-view/start', { packages: again ? again.models.map((model) => model.package) : two ? chosen : chosen.slice(0, 1), length: again ? Math.round(again.count / again.fps) : end! - begin!, start: again ? again.start : begin, mode, every, offset: Number.isInteger(number) ? number : null }); setInfo((current) => current && { ...current, result: null }); } catch (failure) { setError(failure instanceof Error ? failure.message : String(failure)); }
  };

  const url = (camera: Camera, at: number) => `${api}/api/reco-view/image?file=${result!.id}/${camera}-${String(at).padStart(6, '0')}.jpg`;
  // Fetched ahead, so that the pictures do not flicker while playing.
  const ahead = useRef<HTMLImageElement[]>([]);
  useEffect(() => {
    if (!result) return;
    ahead.current = CAMERAS.flatMap((camera) => [1, 2, 3, 4, 5].filter((step) => index + step < result.count).map((step) => { const image = new Image(); image.src = url(camera, index + step); return image; }));
  }, [index, result]);

  const ready = PARTS.every((part) => info?.files[part]?.found);
  const heard = result?.soundOffset;
  const apart = result && heard != null && Math.abs(heard - result.offset) > 5;
  const ballModels = models.filter((entry) => entry.classes?.includes('ball'));
  const jump = (at: number) => { setPlaying(false); setIndex(Math.min(Math.max(0, at), (result?.count ?? 1) - 1)); };

  return <div className="steps-scroll"><div className="steps-content tracking">
    <div className="steps-title"><div><h2>{s.title}</h2><p>{s.intro}</p></div></div>
    <section className="steps-panel tracking-setup">
      <h3 className="reco-step"><b>1</b>{s.files}</h3>
      <ul className="reco-files">{PARTS.map((part) => { const file = info?.files[part]; return <li key={part} className={file?.found ? 'there' : ''}>
        <b>{s.parts[part]}</b><span>{file ? file.name : s.none}{file && !file.found && <em>{s.gone}</em>}</span>
        <button data-hint={s.partHints[part]} type="button" aria-label={`${s.parts[part]}: ${file ? s.change : s.choose}`} className="secondary-button" disabled={busy || picking} onClick={() => void pick(part)}>{file ? s.change : s.choose}</button>
      </li>; })}</ul>
      {info && !ready && <p>{s.panorama}</p>}
      {info && !info.ball && <p role="alert">{s.puck}</p>}
    </section>
    {ready && <section className="steps-panel tracking-setup">
      <h3 className="reco-step"><b>2</b>{s.which}</h3>
      <div className="reco-pictures">{CAMERAS.map((camera) => <figure key={camera}><div className="tracking-picture reco-preview"><img key={`${info!.files[camera]!.name}|${shownAt}|${shift}`} src={`${api}/api/reco-view/preview?camera=${camera}&at=${shownAt}&offset=${shift}&v=${encodeURIComponent(info!.files[camera]!.name)}`} alt={`${s.parts[camera]}, ${clock(shownAt)}`} /></div></figure>)}</div>
      {!!info?.duration && <input className="reco-slider" type="range" aria-label={s.sectionHint} data-hint={s.sectionHint} min={0} max={Math.floor(info.duration)} step={1} value={begin ?? 0} disabled={busy} onChange={(event) => moveTo(Number(event.target.value))} />}
      <div className="tracking-row">
        <label className="steps-field" data-hint={s.fromHint}>{s.from}<input type="text" inputMode="numeric" value={from} disabled={busy} onChange={(event) => setFrom(event.target.value)} /></label>
        <label className="steps-field" data-hint={s.untilHint}>{s.until}<input type="text" inputMode="numeric" value={until} disabled={busy} onChange={(event) => setUntil(event.target.value)} /></label>
        <span className="reco-note">{s.sync}</span>
      </div>
      {!valid && <p role="alert" className="reco-error">{s.tooLong}</p>}
    </section>}
    {ready && <section className="steps-panel tracking-setup">
      <h3 className="reco-step"><b>3</b>{two ? s.whoTwo : s.who}</h3>
      <div className="tracking-row">
        <div className="segmented" role="group">
          <button data-hint={s.oneHint} type="button" className={two ? '' : 'active'} aria-pressed={!two} onClick={() => setTwo(false)}>{s.one}</button>
          <button data-hint={s.twoHint} type="button" className={two ? 'active' : ''} aria-pressed={two} onClick={() => setTwo(true)}>{s.two}</button>
        </div>
        {(two ? [0, 1] : [0]).map((slot) => <label key={slot} className="steps-field" data-hint={s.modelHint}>{two ? `${s.model} ${'AB'[slot]}` : s.model}
          <select value={chosen[slot]} disabled={busy} onChange={(event) => setChosen((current) => current.map((value, at) => at === slot ? event.target.value : value))}>
            <option value="">{s.active}</option>{ballModels.map((entry) => <option key={entry.packageID} value={entry.packageID}>{entry.displayName || entry.packageID}</option>)}
          </select></label>)}
        <button data-hint={s.startHint} type="button" className="primary-button" disabled={busy || picking || !info?.ball || !valid || (two && chosen[0] === chosen[1])} onClick={() => void run()}>{s.start}</button>
      </div>
      <details className="steps-advanced"><summary>{s.more}</summary><div className="tracking-row">
        <label className="steps-field" data-hint={s.modeHint}>{s.mode}<select value={mode} disabled={busy} onChange={(event) => setMode(event.target.value as typeof mode)}>{MODES.map((value) => <option key={value} value={value}>{s.modes[value]}</option>)}</select></label>
        <label className="steps-field" data-hint={s.everyHint}>{s.every}<select value={every} disabled={busy} onChange={(event) => setEvery(Number(event.target.value))}>{[1, 2, 3, 4, 5, 6].map((value) => <option key={value} value={value}>{s.everyN(value)}</option>)}</select></label>
        <label className="steps-field" data-hint={s.offsetHint}>{s.offset}<input type="number" step={1} value={offset} placeholder={String(info?.offset ?? 0)} disabled={busy} onChange={(event) => setOffset(event.target.value)} /></label>
      </div>{info?.field === false && <p>{s.noField}</p>}</details>
    </section>}
    {error && <p role="alert" className="reco-error">{error}</p>}
    {apart && !busy && <div className="steps-offer"><span>{s.sound(heard, result.offset)}</span><button data-hint={s.soundHint} type="button" onClick={() => { setOffset(String(heard)); setFrom(clock(result.start)); setUntil(clock(result.start + Math.round(result.count / result.fps))); void run(String(heard), result); }}>{s.soundButton(heard)}</button></div>}
    {result && <>
      <div className="reco-pictures reco-found">{CAMERAS.map((camera) => { const [width, height] = result.sizes[camera]; return <figure key={camera}>
        <div className="tracking-picture" style={{ aspectRatio: `${width} / ${height}` }}>
          <img src={url(camera, index)} alt="" />
          <svg viewBox={`0 0 ${width} ${height}`} aria-hidden="true">{result.models.map((model, slot) => <Marks key={slot} model={model} index={index} camera={camera} width={width} height={height} letter={result.models.length > 1 ? 'AB'[slot] : ''} />)}</svg>
        </div><figcaption>{s.parts[camera]}</figcaption></figure>; })}</div>
      <div className="tracking-transport">
        <button data-hint={playing ? s.pause : s.play} type="button" aria-label={playing ? s.pause : s.play} onClick={() => setPlaying((value) => !value)}><svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true"><path d={playing ? 'M3 2h4v12H3zM9 2h4v12H9z' : 'M3 1.5l11 6.5-11 6.5z'} fill="currentColor" /></svg></button>
        <input type="range" aria-label={s.position} min={0} max={result.count - 1} value={index} onChange={(event) => jump(Number(event.target.value))} />
        <span>{clock(result.start + index / result.fps)}</span>
      </div>
      {result.models.length > 1 && <Duel models={result.models} index={index} s={s} onJump={jump} />}
      <div className={result.models.length > 1 ? 'tracking-sides two' : 'tracking-sides'}>{result.models.map((model, slot) => <Followed key={slot} model={model} result={result} index={index} letter={result.models.length > 1 ? 'AB'[slot] : ''} s={s} url={url} onJump={jump} />)}</div>
      {result.models.some((model) => model.others.some((finds) => finds.length > 0)) && <p className="reco-note">{s.others}</p>}
      {onHardCases && <div className="steps-undo"><span>{s.improve}</span><button data-hint={s.improve} type="button" className="secondary-button" onClick={onHardCases}>{s.improveButton}</button></div>}
    </>}
  </div></div>;
}

/** Two models on the same pictures: who is on the ball when, and where they disagree. */
function Duel({ models, index, s, onJump }: { models: Followed[]; index: number; s: Words; onJump: (at: number) => void }) {
  const [a, b] = models;
  const on = (model: Followed, at: number) => model.steps[at].state === 'tracking';
  const { shares, differences } = useMemo(() => {
    const count = [0, 0, 0, 0], apart: boolean[] = [];
    a.steps.forEach((step, at) => {
      const first = on(a, at), second = on(b, at), one = step.ball, other = b.steps[at].ball;
      count[first && second ? 0 : first ? 1 : second ? 2 : 3] += 1;
      // In the overlap both may follow the same ball in different cameras: only the same camera can be compared.
      apart.push(first !== second || (first && second && !!one && !!other && one.camera === other.camera && Math.hypot((one.x - other.x) * 16, (one.y - other.y) * 9) > 0.5));
    });
    return { shares: count.map((value) => value / a.steps.length), differences: apart.flatMap((value, at) => value && !apart[at - 1] ? [at] : []) };
  }, [a, b]);
  const lead = a.counts.tracking - b.counts.tracking, total = STATES.reduce((sum, key) => sum + a.counts[key], 0) || 1;
  const next = differences.find((at) => at > index) ?? differences[0];
  return <section className="steps-panel reco-duel">
    <div className="steps-title"><div><h3>{Math.abs(lead) / total < 0.02 ? s.equal : s.better(lead > 0 ? 'A' : 'B')}</h3><p>{s.shared}</p></div>
      <button data-hint={s.differHint} type="button" className="secondary-button" disabled={next === undefined} onClick={() => onJump(next)}>{s.differ}</button></div>
    <dl>{[s.both, s.onlyOne('A'), s.onlyOne('B'), s.neither].map((label, at) => <div key={at}><dt>{label}</dt><dd>{percent(shares[at])}</dd></div>)}</dl>
  </section>;
}

/** What one model does in one camera's picture: the ball Reco follows, and the finds it left out. */
function Marks({ model, index, camera, width, height, letter }: { model: Followed; index: number; camera: Camera; width: number; height: number; letter: string }) {
  const { state, ball } = model.steps[index];
  const frame = (find: Find, grow: number) => ({ x: (find.x - find.width / 2) * width - grow, y: (find.y - find.height / 2) * height - grow, width: find.width * width + 2 * grow, height: find.height * height + 2 * grow });
  return <>
    {model.others[index].filter((find) => find.camera === camera).map((find, at) => <rect key={at} {...frame(find, 4)} fill="none" stroke="#c9ced6" strokeWidth="1.5" vectorEffect="non-scaling-stroke" />)}
    {ball?.camera === camera && state !== 'lost' && <>
      <rect {...frame(ball, 14)} fill="none" stroke={color[state]} strokeWidth="3" strokeDasharray={state === 'holding' ? '7 5' : undefined} vectorEffect="non-scaling-stroke" />
      {letter && <text x={ball.x * width} y={frame(ball, 22).y} textAnchor="middle" fontSize={height / 22} fontWeight="700" fill={color[state]}>{letter}</text>}</>}
  </>;
}

/** One model: close-up, what Reco does right now, the course over time and the share of the time. */
function Followed({ model, result, index, letter, s, url, onJump }: { model: Followed; result: Result; index: number; letter: string; s: Words; url: (camera: Camera, at: number) => string; onJump: (at: number) => void }) {
  const { steps, counts } = model;
  const { state, ball } = steps[index];
  // Where the close-up looks: at the ball, or where it was last.
  const places = useMemo(() => { let last: Find | null = null; return steps.map((step) => { last = step.ball ?? last; return last; }); }, [steps]);
  const spot = places[index];
  const side = useMemo(() => {
    const sizes = steps.flatMap((step) => step.ball ? [step.ball.width * result.sizes[step.ball.camera][0]] : []).sort((a, b) => a - b);
    return Math.min(...CAMERAS.map((camera) => result.sizes[camera][1]), Math.max((sizes[Math.floor(sizes.length / 2)] ?? 0) * 6, result.sizes.left[0] * 0.08));
  }, [steps]);
  // Up to 400 columns; the worst state in one counts, so that a short loss stays visible.
  const columns = useMemo(() => {
    const count = Math.min(400, steps.length);
    return Array.from({ length: count }, (_, column) => {
      const part = steps.slice(Math.floor(column * steps.length / count), Math.floor((column + 1) * steps.length / count)).map((step) => step.state);
      return part.includes('lost') ? 'lost' : part.includes('holding') ? 'holding' : 'tracking';
    });
  }, [steps]);
  const losses = useMemo(() => steps.flatMap((step, at) => step.state === 'lost' && (at === 0 || steps[at - 1].state !== 'lost') ? [at] : []), [steps]);
  const next = losses.find((at) => at > index) ?? losses[0];
  const total = STATES.reduce((sum, key) => sum + counts[key], 0) || 1;
  // A share says nothing about being right: show finds spread over the section.
  const samples = useMemo(() => { const found = steps.flatMap((step, at) => step.state === 'tracking' ? [at] : []); return found.length <= 12 ? found : Array.from({ length: 12 }, (_, at) => found[Math.floor((at + 0.5) * found.length / 12)]); }, [steps]);
  const [width, height] = result.sizes[spot?.camera ?? 'left'];
  const inside = (value: number, size: number) => Math.min(Math.max(value - side / 2, 0), size - side);
  const left = inside((spot?.x ?? 0.5) * width, width), top = inside((spot?.y ?? 0.5) * height, height);

  return <section className="steps-panel reco-model">
    <h3>{letter && <b className="tracking-slot">{letter}</b>}{model.name}</h3>
    <div className="tracking-now">
      <div className={`tracking-closeup ${look[state]}`} role="img" aria-label={s.closeup}>
        {spot && <><img src={url(spot.camera, index)} alt="" style={{ width: `${width / side * 100}%`, height: `${height / side * 100}%`, left: `${-left / side * 100}%`, top: `${-top / side * 100}%` }} />
          <svg viewBox={`${left} ${top} ${side} ${side}`} aria-hidden="true"><Marks model={model} index={index} camera={spot.camera} width={width} height={height} letter="" /></svg></>}
      </div>
      <div className="tracking-state">
        <h4><i style={{ background: color[state] }} className={look[state]} />{spot ? s.states[state] : s.never}</h4>
        <p>{!spot ? s.now.never : state === 'tracking' ? s.now.tracking(percent(ball?.confidence ?? 0)) : s.now[state]}</p>
        <svg className="tracking-course" viewBox={`0 0 ${columns.length} 10`} preserveAspectRatio="none" shapeRendering="crispEdges" role="img" aria-label={s.timeline} onClick={(event) => { const box = event.currentTarget.getBoundingClientRect(); onJump(Math.floor((event.clientX - box.left) / box.width * steps.length)); }}>
          {columns.map((value, column) => <rect key={column} x={column} width="1.05" y={value === 'lost' ? 0 : value === 'holding' ? 2.5 : 5} height={value === 'lost' ? 10 : value === 'holding' ? 7.5 : 5} fill={color[value]} />)}
          <rect x={(index + 0.5) / steps.length * columns.length} width={columns.length / 300} height="10" fill="var(--label)" />
        </svg>
        <button data-hint={s.nextHint} type="button" className="secondary-button" disabled={next === undefined} onClick={() => onJump(next)}>{s.next}</button>
      </div>
    </div>
    <div className="tracking-summary">
      <h4>{s.followed(percent(counts.tracking / total))}</h4>
      <div className="tracking-bar" aria-hidden="true">{STATES.map((key) => counts[key] > 0 && <i key={key} style={{ width: `${counts[key] / total * 100}%`, background: color[key] }} />)}</div>
      <ul>{STATES.map((key) => <li key={key}><i style={{ background: color[key] }} />{s.states[key]} {percent(counts[key] / total)}</li>)}</ul>
      {samples.length > 0 && <><h4>{s.samples}</h4><div className="reco-samples">{samples.map((at) => <Sample key={at} find={steps[at].ball!} size={result.sizes[steps[at].ball!.camera]} src={url(steps[at].ball!.camera, at)} label={s.samplesHint(clock(result.start + at / result.fps))} active={at === index} onClick={() => onJump(at)} />)}</div></>}
      <p>{s.check}</p>
    </div>
  </section>;
}

/** A small cut-out around one find. */
function Sample({ find, size: [width, height], src, label, active, onClick }: { find: Find; size: [number, number]; src: string; label: string; active: boolean; onClick: () => void }) {
  const side = Math.min(height, Math.max(find.width * width, find.height * height) * 2 + width * 0.02);
  const left = Math.min(Math.max(find.x * width - side / 2, 0), width - side), top = Math.min(Math.max(find.y * height - side / 2, 0), height - side);
  return <button data-hint={label} type="button" aria-label={label} className={active ? 'active' : ''} onClick={onClick}><img loading="lazy" src={src} alt="" style={{ width: `${width / side * 100}%`, height: `${height / side * 100}%`, left: `${-left / side * 100}%`, top: `${-top / side * 100}%` }} /></button>;
}
