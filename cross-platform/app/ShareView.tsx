import { useEffect, useMemo, useRef, useState, type MouseEvent as ReactMouseEvent, type PointerEvent as ReactPointerEvent } from 'react';
import { ExportResult } from './ExportDialog';
import type { Language, Trainer } from './useTrainer';

type Area = [number, number, number, number]; // shares of the picture: x, y, width, height
type Item = { quality?: { passed: boolean; labels: string; change: string } | null; id: string; key: string; video: string; videoName: string; width: number; height: number; labels?: [string, ...Area][] | null; look: Area[]; areas: Area[]; answer: 'good' | 'out' | null; replaced?: boolean };
type Swap = { hall: boolean; court: boolean; players: boolean; adults: string[] };
type Info = { items: Item[]; videoAreas: Record<string, Area[]>; swap?: Partial<Swap>; adults?: string[]; indoor?: boolean; flux?: 'ready' | 'download' | 'computer' | 'space'; videos?: { id: string; name: string }[] };

const text = {
  de: {
    swapTitle: 'Mit FLUX austauschen', hall: 'Neue Halle', hallHint: 'FLUX gestaltet Wände, Fenster und Decke fotorealistisch neu. Körbe, Tore und Perspektive bleiben.', court: 'Neues Spielfeld', courtHint: 'FLUX gestaltet Boden und Linien neu.', players: 'Neue Spieler', playersHint: 'FLUX ersetzt Spieler und Schiedsrichter durch erfundene Personen in gleicher Haltung. Nur für Videos mit Erwachsenen.', adults: 'Auf welchen Videos sind nur Erwachsene zu sehen?', adultsHint: 'Nur diese Videos bekommen neue Spieler. Auf allen anderen werden sie unkenntlich gemacht.', swapNote: 'Ohne Auswahl werden Spieler nur unkenntlich gemacht. FLUX braucht etwa eine halbe bis zwei Minuten je Bild.', likeness: 'FLUX sieht dabei die echten Spieler. Eine Ähnlichkeit lässt sich nicht ausschließen, vergleiche deshalb jedes Bild mit dem Original.', flux: { computer: 'Dafür braucht es einen Mac mit Apple-Chip und 24 GB Arbeitsspeicher oder eine NVIDIA-Karte mit 12 GB.', space: 'Dafür müssen 25 GB auf der Festplatte frei sein.', download: 'Beim ersten Mal wird FLUX geladen, etwa 16 GB.' }, original: 'Original', originalHint: 'Zum Vergleich dein eigenes Bild zeigen. Es wird nicht weitergegeben.', shown: 'Ergebnis', shownHint: 'Das Bild zeigen, das weitergegeben wird.', alike: 'Ist jemand wiederzuerkennen?', alikeWhy: 'Vergleiche Gesichter und Trikots mit dem Original. Jede Box muss noch zu einem Spieler passen.', newSetting: 'Mit neuer Einstellung vorbereiten', newSettingHint: 'Alle Bilder werden neu vorbereitet. Deine Antworten und Abdeckungen beginnen von vorn.',
    title: 'Datensatz zum Weitergeben', intro: 'Der Trainer entfernt alles Persönliche aus Kopien deiner Bilder. Du siehst jedes Bild an und entscheidest. Deine eigenen Bilder bleiben, wie sie sind.',
    steps: ['Köpfe, Trikots mit Nummer und Name sowie Schriften werden unkenntlich.', 'Zuschauer, Bank und Kampfgericht ohne Box verschwinden aus dem Bild.', 'Logos und Hallenwerbung kann der Trainer übersehen. Die deckst du selbst ab.'],
    prepare: 'Bilder vorbereiten', prepareHint: 'Kopien der geprüften Bilder bereinigen. Das dauert etwa 10 Sekunden je Bild.', again: 'Geänderte Bilder neu vorbereiten', againHint: 'Nur neue oder geänderte Bilder werden bereinigt. Deine Antworten bleiben.', needsMl: 'Dafür zuerst „ML einrichten“ wählen.',
    question: 'Ist noch etwas Persönliches zu sehen?', why: 'Achte auf Gesichter, Namen, Nummern, Vereinslogos und Werbung.', look: 'Gelb umrandet: Hier bitte genau hinsehen.',
    good: 'Nein, kann weitergegeben werden', goodHint: 'Das Bild kommt in den Datensatz.', out: 'Bild weglassen', outHint: 'Das Bild kommt nicht in den Datensatz.',
    cover: 'Zieh einen Rahmen über alles, was noch verschwinden soll.', scope: 'Abdecken', picture: 'In diesem Bild', pictureHint: 'Neue Rahmen gelten nur für dieses Bild.', video: 'Im ganzen Video', videoHint: 'Neue Rahmen gelten für alle Bilder dieses Videos. Gut für Logos und Banner, wenn die Kamera fest steht.', undo: 'Letzten Rahmen entfernen', undoHint: 'Den zuletzt gezogenen Rahmen dieser Art entfernen.',
    progress: (done: number, all: number) => `${done} von ${all} angesehen`, go: (n: number) => `Bild ${n} ansehen`, loupe: 'Vergrößerung', image: 'Bereinigtes Bild', allDone: 'Alle Bilder angesehen', result: (good: number, out: number) => `${good} werden weitergegeben, ${out} bleiben draußen.`,
    create: (n: number) => n === 1 ? 'Datensatz mit 1 Bild erstellen' : `Datensatz mit ${n} Bildern erstellen`, createHint: 'YOLO und COCO in einer ZIP-Datei, nur mit den freigegebenen Bildern.', promise: 'Ob ein Bild wirklich anonym ist, kann kein Programm versprechen. Im Zweifel lass es weg. Wer beim Spiel war, kann Szene oder Halle trotzdem wiedererkennen.',
  },
  en: {
    swapTitle: 'Replace with FLUX', hall: 'New hall', hallHint: 'FLUX repaints walls, windows and ceiling like a photo. Hoops, goals and perspective stay.', court: 'New court', courtHint: 'FLUX repaints floor and lines.', players: 'New players', playersHint: 'FLUX replaces players and referees with invented people in the same pose. Only for videos of adults.', adults: 'Which videos show only adults?', adultsHint: 'Only these videos get new players. In all others they are made unrecognizable.', swapNote: 'Without a choice, players are only made unrecognizable. FLUX takes about half a minute to two minutes per image.', likeness: 'FLUX sees the real players for this. A likeness cannot be ruled out, so compare every image with the original.', flux: { computer: 'This takes a Mac with an Apple chip and 24 GB of memory, or an NVIDIA card with 12 GB.', space: 'This needs 25 GB of free disk space.', download: 'The first time, FLUX is downloaded, about 16 GB.' }, original: 'Original', originalHint: 'Show your own image for comparison. It is not shared.', shown: 'Result', shownHint: 'Show the image that will be shared.', alike: 'Can anybody be recognized?', alikeWhy: 'Compare faces and shirts with the original. Every box must still fit a player.', newSetting: 'Prepare with the new setting', newSettingHint: 'All images are prepared again. Your answers and covered areas start over.',
    title: 'Dataset for sharing', intro: 'The trainer removes everything personal from copies of your images. You look at each one and decide. Your own images stay as they are.',
    steps: ['Heads, shirts with number and name, and writing become unrecognizable.', 'Spectators, bench and officials’ table without a box disappear from the image.', 'The trainer can miss logos and advertising. You cover those yourself.'],
    prepare: 'Prepare images', prepareHint: 'Clean copies of the checked images. This takes about 10 seconds per image.', again: 'Prepare changed images again', againHint: 'Only new or changed images are cleaned. Your answers stay.', needsMl: 'Choose “Set up ML” first.',
    question: 'Is anything personal still visible?', why: 'Watch for faces, names, numbers, club logos and advertising.', look: 'Outlined in yellow: please look closely here.',
    good: 'No, it can be shared', goodHint: 'The image goes into the dataset.', out: 'Leave this image out', outHint: 'The image does not go into the dataset.',
    cover: 'Drag a frame over anything that should still disappear.', scope: 'Cover', picture: 'In this image', pictureHint: 'New frames only apply to this image.', video: 'In the whole video', videoHint: 'New frames apply to all images of this video. Good for logos and banners when the camera does not move.', undo: 'Remove last frame', undoHint: 'Remove the most recent frame of this kind.',
    progress: (done: number, all: number) => `${done} of ${all} checked`, go: (n: number) => `Look at image ${n}`, loupe: 'Enlarged view', image: 'Cleaned image', allDone: 'All images checked', result: (good: number, out: number) => `${good} will be shared, ${out} are left out.`,
    create: (n: number) => n === 1 ? 'Create dataset with 1 image' : `Create dataset with ${n} images`, createHint: 'YOLO and COCO in one ZIP file, with the approved images only.', promise: 'No program can promise that an image is truly anonymous. If in doubt, leave it out. Somebody who was at the match may still recognize the scene or the hall.',
  },
  es: {
    swapTitle: 'Sustituir con FLUX', hall: 'Pabellón nuevo', hallHint: 'FLUX rehace paredes, ventanas y techo con aspecto de foto. Canastas, porterías y perspectiva se conservan.', court: 'Pista nueva', courtHint: 'FLUX rehace el suelo y las líneas.', players: 'Jugadores nuevos', playersHint: 'FLUX sustituye a jugadores y árbitros por personas inventadas en la misma postura. Solo para vídeos con adultos.', adults: '¿En qué vídeos se ven solo adultos?', adultsHint: 'Solo estos vídeos reciben jugadores nuevos. En los demás quedan irreconocibles.', swapNote: 'Sin elegir nada, los jugadores solo quedan irreconocibles. FLUX tarda entre medio minuto y dos minutos por imagen.', likeness: 'FLUX ve para ello a los jugadores reales. No se puede descartar un parecido; compara cada imagen con el original.', flux: { computer: 'Se necesita un Mac con chip de Apple y 24 GB de memoria o una tarjeta NVIDIA con 12 GB.', space: 'Se necesitan 25 GB libres en el disco.', download: 'La primera vez se descarga FLUX, unos 16 GB.' }, original: 'Original', originalHint: 'Mostrar tu propia imagen para comparar. No se comparte.', shown: 'Resultado', shownHint: 'Mostrar la imagen que se compartirá.', alike: '¿Se reconoce a alguien?', alikeWhy: 'Compara caras y camisetas con el original. Cada cuadro debe seguir encajando con un jugador.', newSetting: 'Preparar con el nuevo ajuste', newSettingHint: 'Todas las imágenes se preparan de nuevo. Tus respuestas y zonas tapadas empiezan de cero.',
    title: 'Conjunto de datos para compartir', intro: 'El entrenador elimina todo lo personal de copias de tus imágenes. Tú miras cada una y decides. Tus propias imágenes no cambian.',
    steps: ['Las cabezas, las camisetas con número y nombre y los textos quedan irreconocibles.', 'El público, el banquillo y la mesa sin cuadro desaparecen de la imagen.', 'El programa puede pasar por alto logotipos y publicidad. Esos los tapas tú.'],
    prepare: 'Preparar imágenes', prepareHint: 'Limpiar copias de las imágenes revisadas. Tarda unos 10 segundos por imagen.', again: 'Preparar de nuevo las imágenes cambiadas', againHint: 'Solo se limpian las imágenes nuevas o cambiadas. Tus respuestas se conservan.', needsMl: 'Primero elige «Configurar ML».',
    question: '¿Se ve todavía algo personal?', why: 'Fíjate en caras, nombres, números, escudos y publicidad.', look: 'Con borde amarillo: mira aquí con atención.',
    good: 'No, se puede compartir', goodHint: 'La imagen entra en el conjunto de datos.', out: 'Dejar fuera esta imagen', outHint: 'La imagen no entra en el conjunto de datos.',
    cover: 'Dibuja un marco sobre todo lo que aún deba desaparecer.', scope: 'Tapar', picture: 'En esta imagen', pictureHint: 'Los marcos nuevos solo valen para esta imagen.', video: 'En todo el vídeo', videoHint: 'Los marcos nuevos valen para todas las imágenes de este vídeo. Útil para logotipos y carteles si la cámara no se mueve.', undo: 'Quitar el último marco', undoHint: 'Quitar el marco más reciente de este tipo.',
    progress: (done: number, all: number) => `${done} de ${all} revisadas`, go: (n: number) => `Ver la imagen ${n}`, loupe: 'Vista ampliada', image: 'Imagen limpia', allDone: 'Todas las imágenes revisadas', result: (good: number, out: number) => `${good} se compartirán, ${out} se quedan fuera.`,
    create: (n: number) => n === 1 ? 'Crear conjunto con 1 imagen' : `Crear conjunto con ${n} imágenes`, createHint: 'YOLO y COCO en un archivo ZIP, solo con las imágenes aprobadas.', promise: 'Ningún programa puede prometer que una imagen sea realmente anónima. Si dudas, déjala fuera. Quien estuvo en el partido aún puede reconocer la escena o el pabellón.',
  },
  fr: {
    swapTitle: 'Remplacer avec FLUX', hall: 'Nouvelle salle', hallHint: 'FLUX refait murs, fenêtres et plafond comme sur une photo. Paniers, buts et perspective restent.', court: 'Nouveau terrain', courtHint: 'FLUX refait le sol et les lignes.', players: 'Nouveaux joueurs', playersHint: 'FLUX remplace joueurs et arbitres par des personnes inventées dans la même posture. Seulement pour les vidéos avec des adultes.', adults: 'Quelles vidéos ne montrent que des adultes ?', adultsHint: 'Seules ces vidéos reçoivent de nouveaux joueurs. Dans les autres, ils sont rendus méconnaissables.', swapNote: 'Sans choix, les joueurs sont seulement rendus méconnaissables. FLUX demande entre une demi-minute et deux minutes par image.', likeness: 'FLUX voit pour cela les vrais joueurs. Une ressemblance ne peut être exclue, compare donc chaque image avec l’original.', flux: { computer: 'Il faut un Mac avec une puce Apple et 24 Go de mémoire, ou une carte NVIDIA de 12 Go.', space: 'Il faut 25 Go libres sur le disque.', download: 'La première fois, FLUX est téléchargé, environ 16 Go.' }, original: 'Original', originalHint: 'Afficher ta propre image pour comparer. Elle n’est pas partagée.', shown: 'Résultat', shownHint: 'Afficher l’image qui sera partagée.', alike: 'Peut-on reconnaître quelqu’un ?', alikeWhy: 'Compare visages et maillots avec l’original. Chaque boîte doit encore correspondre à un joueur.', newSetting: 'Préparer avec le nouveau réglage', newSettingHint: 'Toutes les images sont préparées à nouveau. Tes réponses et zones couvertes repartent de zéro.',
    title: 'Jeu de données à partager', intro: 'Le programme retire tout ce qui est personnel de copies de tes images. Tu regardes chacune et tu décides. Tes propres images ne changent pas.',
    steps: ['Les têtes, les maillots avec numéro et nom et les textes deviennent méconnaissables.', 'Le public, le banc et la table de marque sans boîte disparaissent de l’image.', 'Le programme peut manquer des logos et des publicités. Tu les couvres toi-même.'],
    prepare: 'Préparer les images', prepareHint: 'Nettoyer des copies des images vérifiées. Compte environ 10 secondes par image.', again: 'Préparer à nouveau les images modifiées', againHint: 'Seules les images nouvelles ou modifiées sont nettoyées. Tes réponses restent.', needsMl: 'Choisis d’abord « Configurer le ML ».',
    question: 'Voit-on encore quelque chose de personnel ?', why: 'Cherche les visages, noms, numéros, logos de club et publicités.', look: 'Entouré de jaune : regarde bien ici.',
    good: 'Non, elle peut être partagée', goodHint: 'L’image entre dans le jeu de données.', out: 'Laisser cette image de côté', outHint: 'L’image n’entre pas dans le jeu de données.',
    cover: 'Trace un cadre sur tout ce qui doit encore disparaître.', scope: 'Couvrir', picture: 'Dans cette image', pictureHint: 'Les nouveaux cadres ne valent que pour cette image.', video: 'Dans toute la vidéo', videoHint: 'Les nouveaux cadres valent pour toutes les images de cette vidéo. Pratique pour les logos et bannières si la caméra est fixe.', undo: 'Retirer le dernier cadre', undoHint: 'Retirer le cadre le plus récent de ce type.',
    progress: (done: number, all: number) => `${done} sur ${all} vérifiées`, go: (n: number) => `Voir l’image ${n}`, loupe: 'Vue agrandie', image: 'Image nettoyée', allDone: 'Toutes les images sont vérifiées', result: (good: number, out: number) => `${good} seront partagées, ${out} restent de côté.`,
    create: (n: number) => n === 1 ? 'Créer le jeu avec 1 image' : `Créer le jeu avec ${n} images`, createHint: 'YOLO et COCO dans un fichier ZIP, avec les images approuvées seulement.', promise: 'Aucun programme ne peut promettre qu’une image est vraiment anonyme. Dans le doute, laisse-la de côté. Une personne présente au match peut encore reconnaître la scène ou la salle.',
  },
};

/** Sharing without personal data: clean copies, look at every one, export what a person approved. */
export default function ShareView({ trainer }: { trainer: Trainer }) {
  const { api, isWorking, language, post, runML, worker } = trainer;
  const s = text[language];
  const [info, setInfo] = useState<Info | null>(null);
  const [current, setCurrent] = useState<string | null>(null);
  const [showLabels, setShowLabels] = useState(true);
  const [original, setOriginal] = useState(false);
  const [scope, setScope] = useState<'picture' | 'video'>('picture');
  const [error, setError] = useState<string | null>(null);
  const [chosen, setChosen] = useState<Swap | null>(null); // null: as the pictures are now

  useEffect(() => {
    if (isWorking || !worker?.projectRoot) return;
    let active = true;
    post('/api/share').then((result) => { if (active) { setInfo(result as unknown as Info); setChosen(null); } }, (failure) => { if (active) setError(String(failure)); });
    return () => { active = false; };
  }, [isWorking, worker?.projectRoot]);

  // Those with something to look at first.
  const items = useMemo(() => [...(info?.items ?? [])].sort((a, b) => Number(b.look.length > 0) - Number(a.look.length > 0)), [info]);
  const item = items.find((entry) => entry.id === current) ?? items.find((entry) => !entry.answer) ?? null;
  const good = items.filter((entry) => entry.answer === 'good').length, out = items.filter((entry) => entry.answer === 'out').length;
  const own = item ? scope === 'video' ? info?.videoAreas[item.video] ?? [] : item.areas : [];

  async function attempt(action: () => Promise<unknown>) {
    setError(null);
    try { await action(); return true; } catch (failure) { setError(failure instanceof Error ? failure.message : String(failure)); return false; }
  }
  const change = (id: string, patch: Partial<Item>) => setInfo((now) => now && { ...now, items: now.items.map((entry) => entry.id === id ? { ...entry, ...patch } : entry) });
  async function answer(value: 'good' | 'out') {
    if (value === 'good' && item?.quality?.passed === false) return;
    if (!item || isWorking || !await attempt(() => post('/api/share/answer', { id: item.id, answer: value }))) return;
    change(item.id, { answer: value });
    const place = items.indexOf(item);
    setOriginal(false);
    setCurrent([...items.slice(place + 1), ...items.slice(0, place)].find((entry) => !entry.answer)?.id ?? null);
  }
  async function cover(areas: Area[]) {
    if (!item || isWorking || !await attempt(() => post('/api/share/answer', { id: item.id, areas, scope }))) return;
    if (scope === 'video') setInfo((now) => now && { ...now, videoAreas: { ...now.videoAreas, [item.video]: areas } }); else change(item.id, { areas });
  }
  function compare(event: ReactMouseEvent<HTMLButtonElement>, real: boolean) {
    setOriginal(real);
    if (event.detail > 0) event.currentTarget.blur(); // clicked: Enter goes on approving images
  }
  const keys = useRef({ answer, move: (_by: number) => {} });
  keys.current = { answer, move: (by) => { const next = item && items[items.indexOf(item) + by]; if (next) setCurrent(next.id); } };
  useEffect(() => {
    const press = (event: KeyboardEvent) => {
      if (event.metaKey || event.ctrlKey || event.altKey || event.repeat || document.querySelector('[role="dialog"]') || (event.target as HTMLElement).closest?.(event.key === 'Enter' ? 'button, input, select, textarea' : 'input, select, textarea')) return;
      if (event.key === 'Enter') void keys.current.answer('good'); else if (event.key === '0') void keys.current.answer('out');
      else if (event.key === 'ArrowRight') keys.current.move(1); else if (event.key === 'ArrowLeft') keys.current.move(-1); else return;
      event.preventDefault();
    };
    window.addEventListener('keydown', press);
    return () => window.removeEventListener('keydown', press);
  }, []);

  const problem = error && <div className="benchmark-error" role="alert">{error}</div>;
  const prepared: Swap = { hall: !!info?.swap?.hall, court: !!info?.swap?.court, players: !!info?.swap?.players, adults: info?.adults ?? [] }, swap = chosen ?? prepared;
  const key = (value: Swap) => JSON.stringify([value.hall, value.court, value.players && [...value.adults].sort()]);
  const changed = key(swap) !== key(prepared), unnamed = swap.players && !swap.adults.length;
  const blocked = info?.flux === 'computer' || info?.flux === 'space';
  const switches = <div className="share-switches" role="group" aria-label={s.swapTitle}>
    {([['hall', s.hall, s.hallHint], ['court', s.court, s.courtHint], ['players', s.players, s.playersHint]] as const).filter(([part]) => part === 'players' || info?.indoor !== false).map(([part, label, hint]) => <label key={part} data-hint={hint}>
      <input type="checkbox" role="switch" checked={swap[part]} disabled={isWorking || (blocked && !swap[part])} onChange={(event) => setChosen({ ...swap, [part]: event.target.checked })} /><span>{label}<small>{hint}</small></span>
    </label>)}
    {swap.players && <fieldset><legend>{s.adults}</legend>{(info?.videos ?? []).map((video) => <label key={video.id} data-hint={s.adultsHint}>
      <input type="checkbox" checked={swap.adults.includes(video.id)} disabled={isWorking} onChange={(event) => setChosen({ ...swap, adults: event.target.checked ? [...swap.adults, video.id] : swap.adults.filter((id) => id !== video.id) })} /><span>{video.name}</span>
    </label>)}<p>{s.adultsHint} {s.likeness}</p></fieldset>}
    {info?.flux && info.flux !== 'ready' && (blocked || swap.hall || swap.court || swap.players) && <p>{s.flux[info.flux]}</p>}
  </div>;
  const prepare = (label: string, hint: string, first: boolean) => <button data-hint={hint} type="button" className={first ? 'primary-button' : 'secondary-button'} disabled={isWorking || !worker?.mlReady || unnamed} onClick={() => void attempt(() => post('/api/share/prepare', swap))}>{label}</button>;
  if (!info) return <div className="steps-empty">{problem}</div>;
  if (!items.length) return <div className="steps-scroll"><div className="steps-content">
    <div className="steps-title"><div><h2>{s.title}</h2><p>{s.intro}</p></div></div>
    <section className="steps-panel"><ul className="share-steps">{s.steps.map((line) => <li key={line}>{line}</li>)}</ul><p>{s.promise}</p></section>
    <section className="steps-panel">{switches}<p>{s.swapNote}</p></section>
    {!worker?.mlReady && <p role="alert">{s.needsMl}</p>}{problem}
    <div className="steps-actions">{prepare(s.prepare, s.prepareHint, true)}</div>
  </div></div>;

  const strip = <nav className="hard-strip" aria-label={s.progress(good + out, items.length)}>{items.map((entry, index) => <button key={entry.id} data-hint={s.go(index + 1)} aria-label={s.go(index + 1)} aria-current={entry === item ? 'true' : undefined} type="button" className={entry.answer === 'good' ? 'ball' : entry.answer === 'out' ? 'skip' : ''} onClick={() => setCurrent(entry.id)} />)}</nav>;
  const create = <button data-hint={s.createHint} type="button" className={good + out === items.length ? 'primary-button' : 'secondary-button'} disabled={!good || isWorking || changed} onClick={() => void runML('/api/export-dataset', { anonymize: true, formats: ['yolo', 'coco'], zip: true })}>{s.create(good)}</button>;
  const again = changed ? prepare(s.newSetting, s.newSettingHint, true) : prepare(s.again, s.againHint, false);
  const last = worker?.jobs?.recent?.[0];
  const made = last?.type === 'export-dataset' && last.status === 'done' && !isWorking && <ExportResult job={last} language={language} onReveal={(exportName) => void attempt(() => post('/api/reveal-training-folder', { exportName }))} />;
  if (!item) return <div className="steps-empty"><h2>{s.allDone}</h2><p>{s.result(good, out)}</p><p>{s.promise}</p>{strip}{problem}{made}{switches}<div className="steps-actions">{again}{create}</div></div>;

  return <div className="steps-editor asking hard share">
    <div className="steps-work">
      <Picture showLabels={showLabels} key={item.id} item={item} src={original ? `${api}/api/frame?id=${encodeURIComponent(item.id)}&v=${item.key}` : `${api}/api/share/image?id=${encodeURIComponent(item.id)}&v=${item.key}`} areas={[...item.areas, ...(info.videoAreas[item.video] ?? [])]} label={s.image} loupe={s.loupe} onArea={(area) => void cover([...own, area])} />
      <div className="hard-bar">{strip}{again}{create}</div>
    </div>
    <aside className="steps-question">
      <p>{s.progress(good + out, items.length)}</p>
      <div><h2>{item.replaced ? s.alike : s.question}</h2><p>{item.replaced ? s.alikeWhy : s.why} {item.look.length > 0 && <strong>{s.look}</strong>}</p></div>
      <div className="segmented" role="group" aria-label={s.original}>
        <button data-hint={s.shownHint} type="button" className={original ? '' : 'active'} aria-pressed={!original} onClick={(event) => compare(event, false)}>{s.shown}</button>
        <button data-hint={s.originalHint} type="button" className={original ? 'active' : ''} aria-pressed={original} onClick={(event) => compare(event, true)}>{s.original}</button>
      </div>
      {item.labels && <label><input type="checkbox" role="switch" checked={showLabels} onChange={event => setShowLabels(event.target.checked)} /> {{ de: 'Labels prüfen', en: 'Check labels', es: 'Revisar etiquetas', fr: 'Vérifier les annotations' }[language]}</label>}
      {item.quality && <div role="status">
        <strong>ComfyUI · {item.quality.passed ? s.shown : s.out}</strong>
        <p>{item.quality.labels}</p><p>{item.quality.change}</p>
        {!item.quality.passed && <p>{{ de: 'Beim erneuten Vorbereiten wird eine neue Variante erzeugt.', en: 'Prepare again to generate another version.', es: 'Vuelve a preparar para generar otra versión.', fr: 'Relancez la préparation pour générer une autre version.' }[language]}</p>}
      </div>}
      <button data-hint={s.goodHint} type="button" className="primary-button" disabled={isWorking || item.quality?.passed === false} onClick={() => void answer('good')}>{s.good} <kbd>Enter</kbd></button>
      <button data-hint={s.outHint} type="button" className="secondary-button" disabled={isWorking} onClick={() => void answer('out')}>{s.out} <kbd>0</kbd></button>
      <p>{s.cover}</p>
      <div className="segmented" role="group" aria-label={s.scope}>
        <button data-hint={s.pictureHint} type="button" className={scope === 'picture' ? 'active' : ''} aria-pressed={scope === 'picture'} onClick={() => setScope('picture')}>{s.picture}</button>
        <button data-hint={s.videoHint} type="button" className={scope === 'video' ? 'active' : ''} aria-pressed={scope === 'video'} onClick={() => setScope('video')}>{s.video}</button>
      </div>
      <button data-hint={s.undoHint} type="button" className="secondary-button" disabled={!own.length || isWorking} onClick={() => void cover(own.slice(0, -1))}>{s.undo}</button>
      {switches}
      {problem}
      <p className="hard-source">{item.videoName}</p>
    </aside>
  </div>;
}

/** The cleaned picture with everything covered by hand; dragging covers more. Below it, what is under the pointer, enlarged. */
function Picture({ showLabels, item, src, areas, label, loupe, onArea }: { showLabels: boolean; item: Item; src: string; areas: Area[]; label: string; loupe: string; onArea: (area: Area) => void }) {
  const { width, height } = item;
  const svg = useRef<SVGSVGElement>(null);
  const start = useRef<[number, number] | null>(null);
  const [draft, setDraft] = useState<Area | null>(null);
  const first = item.look[0];
  const [look, setLook] = useState<[number, number]>(first ? [first[0] + first[2] / 2, first[1] + first[3] / 2] : [0.5, 0.5]);
  function at(event: ReactPointerEvent): [number, number] {
    const matrix = svg.current?.getScreenCTM();
    if (!matrix) return [0, 0];
    const point = new DOMPoint(event.clientX, event.clientY).matrixTransform(matrix.inverse());
    return [Math.min(1, Math.max(0, point.x / width)), Math.min(1, Math.max(0, point.y / height))];
  }
  const cover = (area: Area, key: string | number, className: string) => <rect key={key} className={className} x={area[0] * width} y={area[1] * height} width={area[2] * width} height={area[3] * height} vectorEffect="non-scaling-stroke" />;
  const shapes = <><image href={src} width={width} height={height} />{areas.map((area, index) => cover(area, index, 'share-cover'))}
    {showLabels && item.labels?.map(([name, x, y, w, h], i) => {
      // Mirror share_export.covered, including its strict half-area threshold.
      if (areas.some(([a,b,c,d]) => Math.max(0, Math.min(x+w,a+c)-Math.max(x,a)) * Math.max(0, Math.min(y+h,b+d)-Math.max(y,b)) > w*h/2)) return null;
      const color = name === 'ball' || name === 'puck' ? '#ff90db' : '#50ffdc';
      const size = width / 145;
      return <g key={i} pointerEvents="none">
        <rect x={x*width} y={y*height} width={w*width} height={h*height} fill="none" stroke={color} strokeWidth={1.5} vectorEffect="non-scaling-stroke" />
        <text x={x*width} y={Math.max(size, y*height-size/4)} fontSize={size} fill={color} stroke="#101720" strokeWidth={size/5} paintOrder="stroke">{name}</text>
      </g>;
    })}</>;
  const tall = height * 0.3, wide = tall * 3;
  return <>
    <svg ref={svg} className="hard-picture" role="img" aria-label={label} viewBox={`0 0 ${width} ${height}`}
      onPointerDown={(event) => { if (event.button !== 0) return; event.preventDefault(); (document.activeElement as HTMLElement | null)?.blur(); event.currentTarget.setPointerCapture(event.pointerId); start.current = at(event); }}
      onPointerMove={(event) => { const [x, y] = at(event); setLook([x, y]); if (start.current) { const [a, b] = start.current; setDraft([Math.min(a, x), Math.min(b, y), Math.abs(x - a), Math.abs(y - b)]); } }}
      onPointerUp={() => { if (start.current && draft && draft[2] * width > 4 && draft[3] * height > 4) onArea(draft); start.current = null; setDraft(null); }}
      onPointerCancel={() => { start.current = null; setDraft(null); }}>
      {shapes}{item.look.map((area, index) => cover(area, index, 'share-look'))}{draft && cover(draft, 'draft', 'share-cover')}
    </svg>
    <svg className="share-loupe" role="img" aria-label={loupe} viewBox={`${Math.min(Math.max(look[0] * width - wide / 2, 0), Math.max(0, width - wide))} ${Math.min(Math.max(look[1] * height - tall / 2, 0), height - tall)} ${wide} ${tall}`}>{shapes}</svg>
  </>;
}
