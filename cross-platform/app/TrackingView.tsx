import { useEffect, useMemo, useRef, useState } from 'react';
import { indexAt, stateColor, summarize, useBallTracking, type BallTrackingProps, type Prepared, type Resolved, type Slot, type TrackState } from './BallTrackingPlayer';
import type { SearchVideo } from './HardCasesView';
import type { Language } from './useTrainer';

const text = {
  de: {
    doubtful: (limit: string) => `Auch sehr unsichere Funde zählen mit (ab ${limit}). Viele davon können falsch sein.`,
    closely: 'Genau hinsehen', closelyHint: 'Breite Bilder zusätzlich in Teilen durchsuchen. Findet kleine Bälle, dauert aber länger. Ausgeschaltet siehst du, was das Modell auf dem ganzen Bild erkennt.', surely: 'Ein Fund zählt ab', surelyHint: 'Ab welcher Sicherheit ein Fund als Ball zählt. Das lässt sich auch nach dem Lauf ändern.', shy: (share: string, limit: string) => `Das Modell ist sehr unsicher: In ${share} der Bilder sieht es einen möglichen Ball, aber mit wenig Sicherheit. Zähle Funde schon ab ${limit}, um sie zu sehen.`, shyButton: (limit: string) => `Ab ${limit} zählen`, neverTitle: 'Nicht gefunden',
    states: { detected: 'Erkannt', guessed: 'Vermutet', lost: 'Verloren' }, now: { detected: (n: string) => `Das Modell sieht den Ball, Sicherheit ${n}.`, interpolated: 'Das Modell sieht ihn gerade nicht. Der Platz ist aus den Funden davor und danach berechnet.', coasting: 'Das Modell sieht ihn gerade nicht. Das ist die Stelle, an der er zuletzt war.', lost: 'Das Modell hat den Ball verloren. Der Ausschnitt zeigt, wo es ihn zuletzt gesehen hat.', never: 'Das Modell hat den Ball noch nicht gefunden.' }, closeup: 'Ausschnitt rund um den Ball', timeline: 'Verlauf', nextLost: 'Nächste verlorene Stelle', nextLostHint: 'Zu der Stelle springen, an der das Modell den Ball als Nächstes verliert.', video: 'Video', file: 'Andere Datei …', start: 'Ball verfolgen', improve: 'Verliert das Modell den Ball zu oft? Such die kniffligen Bilder heraus und label sie.', improveButton: 'Knifflige Bilder finden',
    title: 'Ball-Tracking', intro: 'Lass ein Modell den Ball in einem Video suchen und sieh dir an, wo es ihn verliert. Achte darauf, ob der Punkt wirklich auf dem Ball liegt.', one: 'Ein Modell', two: 'Zwei vergleichen', twoHint: 'Zwei Modelle nebeneinander laufen lassen.', oneHint: 'Nur ein Modell laufen lassen.',
    pick: 'Video auswählen', other: 'Anderes Video', same: 'Gleiches Video wie A', model: 'Modell', active: 'Aktives Modell', section: 'Abschnitt', seconds: (n: string) => `${n} Sekunden`, minutes: (n: number) => n === 1 ? '1 Minute' : `${n} Minuten`, shares: ['ein Viertel des Videos', 'das halbe Video', 'drei Viertel des Videos', 'das ganze Video'],
    from: 'Ab Sekunde', more: 'Feineinstellungen', every: 'Bilder pro Sekunde', sparse: 'Bei so wenigen Bildern werden Lücken und Sprünge nur grob erkannt.', bridge: 'Lücken überbrücken bis', bridgeHint: 'Fehlt der Ball kürzer als das, wird sein Weg dazwischen berechnet.',
    tracked: (n: string) => `Ball in ${n} der Zeit verfolgt`, confidence: (n: string) => `Sicherheit im Schnitt ${n}`, play: 'Abspielen', pause: 'Anhalten', position: 'Stelle im Video', emptySide: 'Wähle ein Video für diese Seite.', running: 'Der Ball wird gesucht …',
    both: 'Beide finden den Ball', onlyA: 'Nur A', onlyB: 'Nur B',
  },
  en: {
    doubtful: (limit: string) => `Very unsure finds count as well (from ${limit}). Many of them may be wrong.`,
    closely: 'Look closely', closelyHint: 'Also search wide pictures part by part. Finds small balls but takes longer. Switched off, you see what the model recognises in the whole picture.', surely: 'A find counts from', surelyHint: 'From which confidence a find counts as the ball. You can change this after the run as well.', shy: (share: string, limit: string) => `The model is very unsure: it sees a possible ball in ${share} of the images, but with little confidence. Count finds from ${limit} to see them.`, shyButton: (limit: string) => `Count from ${limit}`, neverTitle: 'Not found',
    states: { detected: 'Detected', guessed: 'Guessed', lost: 'Lost' }, now: { detected: (n: string) => `The model sees the ball, confidence ${n}.`, interpolated: 'The model does not see it right now. The place is calculated from the finds before and after.', coasting: 'The model does not see it right now. This is where it was last.', lost: 'The model has lost the ball. The close-up shows where it saw it last.', never: 'The model has not found the ball yet.' }, closeup: 'Close-up around the ball', timeline: 'Course', nextLost: 'Next place it is lost', nextLostHint: 'Jump to where the model loses the ball next.', video: 'Video', file: 'Another file …', start: 'Follow the ball', improve: 'Does the model lose the ball too often? Pick out the tricky images and label them.', improveButton: 'Find tricky images',
    title: 'Ball tracking', intro: 'Let a model look for the ball in a video and see where it loses it. Check that the dot really is on the ball.', one: 'One model', two: 'Compare two', twoHint: 'Run two models side by side.', oneHint: 'Run one model only.',
    pick: 'Choose video', other: 'Another video', same: 'Same video as A', model: 'Model', active: 'Active model', section: 'Section', seconds: (n: string) => `${n} seconds`, minutes: (n: number) => n === 1 ? '1 minute' : `${n} minutes`, shares: ['a quarter of the video', 'half the video', 'three quarters of the video', 'the whole video'],
    from: 'From second', more: 'Fine tuning', every: 'Images per second', sparse: 'With so few images, gaps and jumps are only seen roughly.', bridge: 'Bridge gaps up to', bridgeHint: 'If the ball is missing for less than this, its path in between is calculated.',
    tracked: (n: string) => `Ball followed ${n} of the time`, confidence: (n: string) => `Average confidence ${n}`, play: 'Play', pause: 'Pause', position: 'Position in the video', emptySide: 'Choose a video for this side.', running: 'Looking for the ball …',
    both: 'Both find the ball', onlyA: 'Only A', onlyB: 'Only B',
  },
  es: {
    doubtful: (limit: string) => `También cuentan detecciones muy dudosas (desde ${limit}). Muchas pueden ser erróneas.`,
    closely: 'Mirar de cerca', closelyHint: 'Buscar también por partes en las imágenes anchas. Encuentra balones pequeños, pero tarda más. Desactivado, ves lo que el modelo reconoce en la imagen completa.', surely: 'Una detección cuenta desde', surelyHint: 'Desde qué confianza una detección cuenta como balón. También se puede cambiar después.', shy: (share: string, limit: string) => `El modelo duda mucho: en el ${share} de las imágenes ve un posible balón, pero con poca confianza. Cuenta las detecciones desde ${limit} para verlas.`, shyButton: (limit: string) => `Contar desde ${limit}`, neverTitle: 'No encontrado',
    states: { detected: 'Detectado', guessed: 'Supuesto', lost: 'Perdido' }, now: { detected: (n: string) => `El modelo ve el balón, confianza ${n}.`, interpolated: 'El modelo no lo ve ahora. El lugar se calcula con las detecciones de antes y después.', coasting: 'El modelo no lo ve ahora. Aquí estaba la última vez.', lost: 'El modelo ha perdido el balón. El recorte muestra dónde lo vio por última vez.', never: 'El modelo aún no ha encontrado el balón.' }, closeup: 'Recorte alrededor del balón', timeline: 'Recorrido', nextLost: 'Siguiente pérdida', nextLostHint: 'Ir al siguiente punto en que el modelo pierde el balón.', video: 'Vídeo', file: 'Otro archivo …', start: 'Seguir el balón', improve: '¿El modelo pierde el balón demasiado? Busca las imágenes difíciles y etiquétalas.', improveButton: 'Encontrar imágenes difíciles',
    title: 'Seguimiento del balón', intro: 'Deja que un modelo busque el balón en un vídeo y mira dónde lo pierde. Comprueba que el punto esté de verdad sobre el balón.', one: 'Un modelo', two: 'Comparar dos', twoHint: 'Ejecutar dos modelos lado a lado.', oneHint: 'Ejecutar un solo modelo.',
    pick: 'Elegir vídeo', other: 'Otro vídeo', same: 'Mismo vídeo que A', model: 'Modelo', active: 'Modelo activo', section: 'Tramo', seconds: (n: string) => `${n} segundos`, minutes: (n: number) => n === 1 ? '1 minuto' : `${n} minutos`, shares: ['un cuarto del vídeo', 'la mitad del vídeo', 'tres cuartos del vídeo', 'todo el vídeo'],
    from: 'Desde el segundo', more: 'Ajustes finos', every: 'Imágenes por segundo', sparse: 'Con tan pocas imágenes, los huecos y saltos solo se ven de forma aproximada.', bridge: 'Cubrir huecos de hasta', bridgeHint: 'Si el balón falta menos tiempo, se calcula su recorrido intermedio.',
    tracked: (n: string) => `Balón seguido el ${n} del tiempo`, confidence: (n: string) => `Confianza media ${n}`, play: 'Reproducir', pause: 'Pausar', position: 'Posición en el vídeo', emptySide: 'Elige un vídeo para este lado.', running: 'Buscando el balón …',
    both: 'Ambos encuentran el balón', onlyA: 'Solo A', onlyB: 'Solo B',
  },
  fr: {
    doubtful: (limit: string) => `Même les détections très incertaines comptent (dès ${limit}). Beaucoup peuvent être fausses.`,
    closely: 'Regarder de près', closelyHint: 'Chercher aussi par parties dans les images larges. Trouve les petits ballons, mais prend plus de temps. Désactivé, tu vois ce que le modèle reconnaît sur l’image entière.', surely: 'Une détection compte dès', surelyHint: 'À partir de quelle confiance une détection compte comme ballon. Modifiable aussi après coup.', shy: (share: string, limit: string) => `Le modèle hésite beaucoup : sur ${share} des images, il voit un ballon possible, mais avec peu de confiance. Compte les détections dès ${limit} pour les voir.`, shyButton: (limit: string) => `Compter dès ${limit}`, neverTitle: 'Introuvable',
    states: { detected: 'Détecté', guessed: 'Supposé', lost: 'Perdu' }, now: { detected: (n: string) => `Le modèle voit le ballon, confiance ${n}.`, interpolated: 'Le modèle ne le voit pas en ce moment. Sa place est calculée d’après les détections d’avant et d’après.', coasting: 'Le modèle ne le voit pas en ce moment. C’est là qu’il était en dernier.', lost: 'Le modèle a perdu le ballon. Le gros plan montre où il l’a vu en dernier.', never: 'Le modèle n’a pas encore trouvé le ballon.' }, closeup: 'Gros plan autour du ballon', timeline: 'Déroulement', nextLost: 'Prochaine perte', nextLostHint: 'Aller au prochain endroit où le modèle perd le ballon.', video: 'Vidéo', file: 'Autre fichier …', start: 'Suivre le ballon', improve: 'Le modèle perd trop souvent le ballon ? Trouve les images difficiles et annote-les.', improveButton: 'Trouver les images difficiles',
    title: 'Suivi du ballon', intro: 'Laisse un modèle chercher le ballon dans une vidéo et regarde où il le perd. Vérifie que le point est bien sur le ballon.', one: 'Un modèle', two: 'En comparer deux', twoHint: 'Lancer deux modèles côte à côte.', oneHint: 'Lancer un seul modèle.',
    pick: 'Choisir une vidéo', other: 'Autre vidéo', same: 'Même vidéo que A', model: 'Modèle', active: 'Modèle actif', section: 'Passage', seconds: (n: string) => `${n} secondes`, minutes: (n: number) => n === 1 ? '1 minute' : `${n} minutes`, shares: ['un quart de la vidéo', 'la moitié de la vidéo', 'trois quarts de la vidéo', 'toute la vidéo'],
    from: 'À partir de la seconde', more: 'Réglages fins', every: 'Images par seconde', sparse: 'Avec si peu d’images, les lacunes et les sauts ne sont vus que grossièrement.', bridge: 'Combler les lacunes jusqu’à', bridgeHint: 'Si le ballon manque moins longtemps, son trajet est calculé.',
    tracked: (n: string) => `Ballon suivi ${n} du temps`, confidence: (n: string) => `Confiance moyenne ${n}`, play: 'Lire', pause: 'Pause', position: 'Position dans la vidéo', emptySide: 'Choisis une vidéo pour ce côté.', running: 'Recherche du ballon …',
    both: 'Les deux trouvent le ballon', onlyA: 'Seul A', onlyB: 'Seul B',
  },
} satisfies Record<Language, unknown>;

export const trackingTitle = (language: Language) => text[language].title;

const SHARES = [0.25, 0.5, 0.75, 1];
const SECONDS = ['25', '60', '300'];
type Seen = 'detected' | 'guessed' | 'lost';
const SEEN: Seen[] = ['detected', 'guessed', 'lost'];
const seenAs = (state: TrackState): Seen => state === 'detected' || state === 'lost' ? state : 'guessed';
const color: Record<Seen, string> = { detected: stateColor.detected, guessed: '#f4b90a', lost: '#d9301c' };
const WEAKEST = 0.05;
const percent = (value: number) => `${Math.round(value * 100)} %`;

/** Watch a model follow the ball: the whole picture, a close-up that moves along, and the course over time.
 *  The state is shared with the old view (useBallTracking); finding images for labeling is HardCasesView. */
export default function TrackingView(props: BallTrackingProps & { onHardCases: () => void }) {
  const s = text[props.language];
  const [closely, setClosely] = useState(true);
  const [surely, setSurely] = useState(0.25);
  const view = useBallTracking(props, { closely, surely });
  const { t, h, compare, preparedA, preparedB, time, duration, step } = view;
  const busy = props.busy;
  const slots: Slot[] = compare ? ['a', 'b'] : ['a'];
  const started = compare || preparedA || view.runningSlot;
  const [videos, setVideos] = useState<SearchVideo[]>([]);
  const [video, setVideo] = useState<string | null>(null);
  useEffect(() => {
    if (!props.projectKey) return;
    let active = true;
    props.post('/api/hard-cases').then((result) => { if (active) setVideos(((result as { videos?: SearchVideo[] }).videos ?? []).filter((item) => item.found)); }, () => undefined);
    return () => { active = false; };
  }, [props.projectKey]);
  // A model early in its training finds the ball but does not believe it: say so instead of showing nothing.
  const share = (limit: number) => (props.simulation?.frames ?? []).filter((frame) => frame.ball && frame.ball.confidence >= limit).length / Math.max(1, props.simulation?.frames.length ?? 0);
  const limit = [0.2, 0.15, 0.1, WEAKEST].find((value) => value < surely && share(value) > 0.2);
  const shy = limit !== undefined && preparedA !== null && share(surely) < share(limit) / 3;
  const source = video ?? videos[0]?.id ?? '';

  const section = <label className="steps-field" data-hint={h.simulationLength}>{s.section}
    <select value={view.fraction ? `share-${view.fraction}` : view.length} disabled={busy} onChange={(event) => { const value = event.target.value; if (value.startsWith('share-')) view.setFraction(Number(value.slice(6))); else { view.setFraction(0); view.setLength(value); } }}>
      {!view.fraction && !SECONDS.includes(view.length) && <option value={view.length}>{s.seconds(view.length)}</option>}
      {SECONDS.map((value) => <option key={value} value={value}>{Number(value) < 60 ? s.seconds(value) : s.minutes(Number(value) / 60)}</option>)}
      {SHARES.map((value, index) => <option key={value} value={`share-${value}`}>{s.shares[index]}</option>)}
    </select></label>;
  const model = (slot: Slot) => view.ballModels.length > 0 && <label className="steps-field" data-hint={h.simulationModel}>{s.model}
    <select value={view.choice[slot]} disabled={busy} onChange={(event) => view.setChoice((current) => ({ ...current, [slot]: event.target.value }))}>
      <option value="">{s.active}</option>
      {view.ballModels.map((entry) => <option key={entry.packageID} value={entry.packageID}>{entry.displayName || entry.packageID}</option>)}
    </select></label>;
  const go = <button data-hint={h.pickClip} type="button" className="primary-button" onClick={() => void view.run('a', false, false, source)} disabled={busy}>{source ? s.start : s.pick}</button>;

  return <div className="steps-scroll"><div className="steps-content tracking">
    <div className="steps-title"><div><h2>{s.title}</h2><p>{s.intro}</p></div>
      <div className="segmented" role="group">
        <button data-hint={s.oneHint} type="button" className={compare ? '' : 'active'} aria-pressed={!compare} onClick={() => view.setCompare(false)}>{s.one}</button>
        <button data-hint={s.twoHint} type="button" className={compare ? 'active' : ''} aria-pressed={compare} onClick={() => view.setCompare(true)}>{s.two}</button>
      </div></div>
    <section className="steps-panel tracking-setup">
      <div className="tracking-row">
        {videos.length > 0 && <label className="steps-field" data-hint={h.pickClip}>{s.video}<select value={source} disabled={busy} onChange={(event) => setVideo(event.target.value)}>{videos.map((item) => <option key={item.id} value={item.id}>{item.name}</option>)}<option value="">{s.file}</option></select></label>}
        {!compare && model('a')}{section}{!compare && go}</div>
      <details className="steps-advanced"><summary>{s.more}</summary><div className="tracking-row">
        <label className="steps-field" data-hint={s.closelyHint}><input type="checkbox" checked={closely} disabled={busy} onChange={(event) => setClosely(event.target.checked)} />{s.closely}</label>
        <label className="steps-field" data-hint={s.surelyHint}>{s.surely}<input type="range" min={WEAKEST} max={0.9} step={0.05} value={surely} onChange={(event) => setSurely(Number(event.target.value))} /><span>{percent(surely)}</span></label>
        <label className="steps-field" data-hint={h.simulationStart}>{s.from}<input type="number" min={0} value={view.start} disabled={busy} onChange={(event) => view.setStart(event.target.value)} /></label>
        <label className="steps-field" data-hint={h.simulationEvery}>{s.every}<select value={view.every} disabled={busy} onChange={(event) => view.setEvery(Number(event.target.value))}>{[1, 2, 3, 4, 6, 12].map((n) => <option key={n} value={n}>{12 / n}</option>)}</select></label>
        <label className="steps-field" data-hint={s.bridgeHint}>{s.bridge}<input type="range" min={0} max={5} step={0.1} value={view.lookaheadSeconds} onChange={(event) => view.setLookaheadSeconds(Number(event.target.value))} /><span>{view.lookaheadSeconds.toFixed(1)} s</span></label>
      </div>{view.every >= 4 && <p>{s.sparse}</p>}</details>
    </section>
    {view.asking && <div className="steps-offer" role="group" aria-label={t.reanalyse}><span>{t.reanalyse}</span><div className="tracking-row">
      <button data-hint={h.reanalyseNo} type="button" className="plain" onClick={view.decline}>{t.reanalyseNo}</button>
      <button data-hint={h.reanalyseYes} type="button" onClick={() => void view.run('a', false, true)}>{t.reanalyseYes}</button></div></div>}
    {shy && !busy && <div className="steps-offer"><span>{s.shy(percent(share(limit)), percent(limit))}</span><button data-hint={s.surelyHint} type="button" onClick={() => setSurely(limit)}>{s.shyButton(percent(limit))}</button></div>}
    {started && <div className={compare ? 'tracking-sides two' : 'tracking-sides'}>{slots.map((slot) => {
      const prepared = view.runningSlot === slot ? null : slot === 'a' ? preparedA : preparedB;
      return <div key={slot} className="tracking-side">
        {compare && <div className="tracking-row"><b className="tracking-slot">{slot.toUpperCase()}</b>{model(slot)}
          {slot === 'a' ? go : <>
            <button data-hint={h.sameVideo} type="button" className="primary-button" onClick={() => void view.run('b', true)} disabled={busy || !preparedA}>{s.same}</button>
            <button data-hint={h.pickClip} type="button" className="secondary-button" onClick={() => void view.run('b')} disabled={busy}>{s.other}</button></>}</div>}
        {prepared ? <Watch prepared={prepared} time={time} api={props.api} slot={slot} s={s} onJump={(at) => { view.setIsPlaying(false); view.setTime(at); }} /> : <div className="tracking-wait">{view.runningSlot === slot ? s.running : s.emptySide}</div>}
        {prepared && <Summary prepared={prepared} s={s} partial={t.partial} surely={surely} />}
      </div>;
    })}</div>}
    {view.shown.length > 0 && <div className="tracking-transport">
      <button data-hint={h.playPause} type="button" aria-label={view.isPlaying ? s.pause : s.play} onClick={() => view.setIsPlaying((value) => !value)}><svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true"><path d={view.isPlaying ? 'M3 2h4v12H3zM9 2h4v12H9z' : 'M3 1.5l11 6.5-11 6.5z'} fill="currentColor" /></svg></button>
      <input type="range" aria-label={s.position} min={0} max={Math.max(0, duration - step)} step={step} value={Math.min(time, Math.max(0, duration - step))} onChange={(event) => view.setTime(Number(event.target.value))} />
      <span>{time.toFixed(1)} / {duration.toFixed(1)} s</span>
    </div>}
    {view.difference && <dl className="tracking-difference">{([[s.both, view.difference.both], [s.onlyA, view.difference.onlyA], [s.onlyB, view.difference.onlyB]] as [string, number][]).map(([label, value]) => <div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}</dl>}
    {view.shown.length > 0 && <div className="steps-undo"><span>{s.improve}</span><button data-hint={s.improve} type="button" className="secondary-button" onClick={props.onHardCases}>{s.improveButton}</button></div>}
  </div></div>;
}

/** One model at work: the picture with the ball's way over the last second, the close-up, and the course. */
function Watch({ prepared, time, api, slot, s, onJump }: { prepared: Prepared; time: number; api: string; slot: Slot; s: (typeof text)[Language]; onJump: (time: number) => void }) {
  const index = indexAt(prepared, time);
  const { frames, resolved } = prepared;
  const frame = frames[index];
  const here = resolved[index];
  const seen = seenAs(here.state);
  const url = (at: number) => `${api}/api/simulation-frame?slot=${slot}&file=${encodeURIComponent(frames[at].file)}&v=${encodeURIComponent(prepared.simulation.id ?? '')}`;

  // Fetched ahead, so that the pictures do not flicker while playing.
  const ahead = useRef<HTMLImageElement[]>([]);
  useEffect(() => { ahead.current = frames.slice(index + 1, index + 6).map((_, offset) => { const image = new Image(); image.src = url(index + 1 + offset); return image; }); }, [index, prepared]);

  // Where the close-up looks: at the ball, or where it was last.
  const last = useMemo(() => { const places: (Resolved | null)[] = []; let found: Resolved | null = null; for (const item of resolved) { if (item.x != null) found = item; places.push(found); } return places; }, [resolved]);
  const spot = last[index];
  const side = useMemo(() => {
    const sizes = frames.flatMap((item) => item.ball?.width ? [Math.max(item.ball.width, item.ball.height ?? 0)] : []).sort((a, b) => a - b);
    return Math.min(frame.height, Math.max((sizes[Math.floor(sizes.length / 2)] ?? 0) * 7, frame.width * 0.07));
  }, [frames]);
  const inside = (value: number, size: number) => Math.min(Math.max(value - side / 2, 0), size - side);
  const left = inside(spot?.x ?? frame.width / 2, frame.width), top = inside(spot?.y ?? frame.height / 2, frame.height);

  const way = [];
  for (let at = Math.max(1, index - Math.round(prepared.fps)); at <= index; at += 1) {
    const from = resolved[at - 1], to = resolved[at];
    if (from.x != null && to.x != null) way.push(<line key={at} x1={from.x} y1={from.y!} x2={to.x} y2={to.y!} stroke={color[seenAs(to.state)]} strokeWidth="3" strokeOpacity={0.25 + 0.6 * (1 - (index - at) / prepared.fps)} vectorEffect="non-scaling-stroke" />);
  }
  // Up to 400 columns; the worst state in one counts, so that a short loss stays visible.
  const columns = useMemo(() => {
    const count = Math.min(400, resolved.length);
    return Array.from({ length: count }, (_, column) => {
      const part = resolved.slice(Math.floor(column * resolved.length / count), Math.floor((column + 1) * resolved.length / count)).map((item) => seenAs(item.state));
      return part.includes('lost') ? 'lost' : part.includes('guessed') ? 'guessed' : 'detected';
    });
  }, [resolved]);
  const starts = useMemo(() => resolved.flatMap((item, at) => item.state === 'lost' && (at === 0 || resolved[at - 1].state !== 'lost') ? [at] : []), [resolved]);
  const next = starts.find((at) => at > index) ?? starts[0];
  const markSide = side * 0.16;
  const ball = frame.ball;
  const marker = here.x != null && <rect x={here.x - (ball?.width ?? markSide) / 2} y={here.y! - (ball?.height ?? markSide) / 2} width={ball?.width ?? markSide} height={ball?.height ?? markSide} fill="none" stroke={color[seen]} strokeWidth="3" strokeDasharray={seen === 'guessed' ? '7 5' : undefined} vectorEffect="non-scaling-stroke" />;

  return <div className="tracking-watch">
    <div className="tracking-picture" style={{ aspectRatio: `${frame.width} / ${frame.height}`, maxWidth: `calc(46vh * ${frame.width / frame.height})` }}>
      <img src={url(index)} alt="" />
      <svg viewBox={`0 0 ${frame.width} ${frame.height}`} aria-hidden="true">{way}{spot && <rect x={left} y={top} width={side} height={side} fill="none" stroke="#fff" strokeOpacity=".75" vectorEffect="non-scaling-stroke" />}{marker}</svg>
    </div>
    <div className="tracking-now">
      <div className={`tracking-closeup ${seen}`} role="img" aria-label={s.closeup}>
        {spot && <img src={url(index)} alt="" style={{ width: `${frame.width / side * 100}%`, height: `${frame.height / side * 100}%`, left: `${-left / side * 100}%`, top: `${-top / side * 100}%` }} />}
        <svg viewBox={`${left} ${top} ${side} ${side}`} aria-hidden="true">{way}{marker}</svg>
      </div>
      <div className="tracking-state">
        <h3><i style={{ background: color[seen] }} className={seen} />{spot ? s.states[seen] : s.neverTitle}</h3>
        <p>{!spot ? s.now.never : here.state === 'detected' ? s.now.detected(percent(ball?.confidence ?? 0)) : s.now[here.state]}</p>
        <svg className="tracking-course" viewBox={`0 0 ${columns.length} 10`} preserveAspectRatio="none" shapeRendering="crispEdges" role="img" aria-label={s.timeline} onClick={(event) => { const box = event.currentTarget.getBoundingClientRect(); onJump((event.clientX - box.left) / box.width * prepared.duration); }}>
          {columns.map((state, column) => <rect key={column} x={column} width="1.05" y={state === 'lost' ? 0 : state === 'guessed' ? 2.5 : 5} height={state === 'lost' ? 10 : state === 'guessed' ? 7.5 : 5} fill={color[state]} />)}
          <rect x={(index + 0.5) / resolved.length * columns.length} width={columns.length / 300} height="10" fill="var(--label)" />
        </svg>
        <button data-hint={s.nextLostHint} type="button" className="secondary-button" disabled={next === undefined} onClick={() => onJump((Math.max(0, next - Math.round(prepared.fps / 3)) + 0.01) / prepared.fps)}>{s.nextLost}</button>
      </div>
    </div>
  </div>;
}

/** How much of the time the ball was followed: one sentence and one bar that is its own legend. */
function Summary({ prepared, s, partial, surely }: { prepared: Prepared; s: (typeof text)[Language]; partial: string; surely: number }) {
  const summary = summarize(prepared);
  const count: Record<Seen, number> = { detected: summary.counts.detected, guessed: summary.counts.interpolated + summary.counts.coasting, lost: summary.counts.lost };
  const share = (state: Seen) => summary.total ? count[state] / summary.total : 0;
  const cut = prepared.simulation.partial;
  return <section className="steps-panel tracking-summary">
    <h3>{s.tracked(percent(summary.tracked))}</h3>
    <p>{[prepared.simulation.model, prepared.simulation.video, summary.avgConfidence == null ? null : s.confidence(percent(summary.avgConfidence))].filter(Boolean).join(', ')}</p>
    <div className="tracking-bar" aria-hidden="true">{SEEN.map((state) => share(state) > 0 && <i key={state} style={{ width: `${share(state) * 100}%`, background: color[state] }} />)}</div>
    <ul>{SEEN.map((state) => <li key={state}><i style={{ background: color[state] }} />{s.states[state]} {percent(share(state))}</li>)}</ul>
    {surely < 0.25 && <p><strong>{s.doubtful(percent(surely))}</strong></p>}
    {cut && <p>{partial.replace('{done}', String(cut.done)).replace('{total}', String(cut.total))}</p>}
  </section>;
}
