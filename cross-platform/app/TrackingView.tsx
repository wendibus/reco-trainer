import { indexAt, SceneList, SimulationStage, stateColor, summarize, useBallTracking, type BallTrackingProps, type Prepared, type Slot, type TrackState } from './BallTrackingPlayer';
import type { Language } from './useTrainer';

const text = {
  de: {
    title: 'Ball-Tracking', intro: 'Lass ein Modell den Ball in einem Video suchen und sieh dir an, wo es ihn verliert. Achte darauf, ob der Punkt wirklich auf dem Ball liegt.', one: 'Ein Modell', two: 'Zwei vergleichen', twoHint: 'Zwei Modelle nebeneinander laufen lassen.', oneHint: 'Nur ein Modell laufen lassen.',
    pick: 'Video auswählen', other: 'Anderes Video', same: 'Gleiches Video wie A', model: 'Modell', active: 'Aktives Modell', section: 'Abschnitt', seconds: (n: string) => `${n} Sekunden`, minutes: (n: number) => n === 1 ? '1 Minute' : `${n} Minuten`, shares: ['ein Viertel des Videos', 'das halbe Video', 'drei Viertel des Videos', 'das ganze Video'],
    from: 'Ab Sekunde', more: 'Feineinstellungen', every: 'Bilder pro Sekunde', sparse: 'Bei so wenigen Bildern werden Lücken und Sprünge nur grob erkannt.', bridge: 'Lücken überbrücken bis', bridgeHint: 'Fehlt der Ball kürzer als das, wird sein Weg dazwischen berechnet.',
    tracked: (n: string) => `Ball in ${n} der Zeit verfolgt`, states: { detected: 'Erkannt', interpolated: 'Überbrückt', coasting: 'Gehalten', lost: 'Verloren' }, confidence: (n: string) => `Sicherheit im Schnitt ${n}`, play: 'Abspielen', pause: 'Anhalten', position: 'Stelle im Video', check: 'Zum Prüfen', emptySide: 'Wähle ein Video für diese Seite.', running: 'Der Ball wird gesucht …',
    both: 'Beide finden den Ball', onlyA: 'Nur A', onlyB: 'Nur B',
  },
  en: {
    title: 'Ball tracking', intro: 'Let a model look for the ball in a video and see where it loses it. Check that the dot really is on the ball.', one: 'One model', two: 'Compare two', twoHint: 'Run two models side by side.', oneHint: 'Run one model only.',
    pick: 'Choose video', other: 'Another video', same: 'Same video as A', model: 'Model', active: 'Active model', section: 'Section', seconds: (n: string) => `${n} seconds`, minutes: (n: number) => n === 1 ? '1 minute' : `${n} minutes`, shares: ['a quarter of the video', 'half the video', 'three quarters of the video', 'the whole video'],
    from: 'From second', more: 'Fine tuning', every: 'Images per second', sparse: 'With so few images, gaps and jumps are only seen roughly.', bridge: 'Bridge gaps up to', bridgeHint: 'If the ball is missing for less than this, its path in between is calculated.',
    tracked: (n: string) => `Ball followed ${n} of the time`, states: { detected: 'Detected', interpolated: 'Bridged', coasting: 'Held', lost: 'Lost' }, confidence: (n: string) => `Average confidence ${n}`, play: 'Play', pause: 'Pause', position: 'Position in the video', check: 'Check them', emptySide: 'Choose a video for this side.', running: 'Looking for the ball …',
    both: 'Both find the ball', onlyA: 'Only A', onlyB: 'Only B',
  },
  es: {
    title: 'Seguimiento del balón', intro: 'Deja que un modelo busque el balón en un vídeo y mira dónde lo pierde. Comprueba que el punto esté de verdad sobre el balón.', one: 'Un modelo', two: 'Comparar dos', twoHint: 'Ejecutar dos modelos lado a lado.', oneHint: 'Ejecutar un solo modelo.',
    pick: 'Elegir vídeo', other: 'Otro vídeo', same: 'Mismo vídeo que A', model: 'Modelo', active: 'Modelo activo', section: 'Tramo', seconds: (n: string) => `${n} segundos`, minutes: (n: number) => n === 1 ? '1 minuto' : `${n} minutos`, shares: ['un cuarto del vídeo', 'la mitad del vídeo', 'tres cuartos del vídeo', 'todo el vídeo'],
    from: 'Desde el segundo', more: 'Ajustes finos', every: 'Imágenes por segundo', sparse: 'Con tan pocas imágenes, los huecos y saltos solo se ven de forma aproximada.', bridge: 'Cubrir huecos de hasta', bridgeHint: 'Si el balón falta menos tiempo, se calcula su recorrido intermedio.',
    tracked: (n: string) => `Balón seguido el ${n} del tiempo`, states: { detected: 'Detectado', interpolated: 'Cubierto', coasting: 'Mantenido', lost: 'Perdido' }, confidence: (n: string) => `Confianza media ${n}`, play: 'Reproducir', pause: 'Pausar', position: 'Posición en el vídeo', check: 'Revisarlas', emptySide: 'Elige un vídeo para este lado.', running: 'Buscando el balón …',
    both: 'Ambos encuentran el balón', onlyA: 'Solo A', onlyB: 'Solo B',
  },
  fr: {
    title: 'Suivi du ballon', intro: 'Laisse un modèle chercher le ballon dans une vidéo et regarde où il le perd. Vérifie que le point est bien sur le ballon.', one: 'Un modèle', two: 'En comparer deux', twoHint: 'Lancer deux modèles côte à côte.', oneHint: 'Lancer un seul modèle.',
    pick: 'Choisir une vidéo', other: 'Autre vidéo', same: 'Même vidéo que A', model: 'Modèle', active: 'Modèle actif', section: 'Passage', seconds: (n: string) => `${n} secondes`, minutes: (n: number) => n === 1 ? '1 minute' : `${n} minutes`, shares: ['un quart de la vidéo', 'la moitié de la vidéo', 'trois quarts de la vidéo', 'toute la vidéo'],
    from: 'À partir de la seconde', more: 'Réglages fins', every: 'Images par seconde', sparse: 'Avec si peu d’images, les lacunes et les sauts ne sont vus que grossièrement.', bridge: 'Combler les lacunes jusqu’à', bridgeHint: 'Si le ballon manque moins longtemps, son trajet est calculé.',
    tracked: (n: string) => `Ballon suivi ${n} du temps`, states: { detected: 'Détecté', interpolated: 'Comblé', coasting: 'Maintenu', lost: 'Perdu' }, confidence: (n: string) => `Confiance moyenne ${n}`, play: 'Lire', pause: 'Pause', position: 'Position dans la vidéo', check: 'Les vérifier', emptySide: 'Choisis une vidéo pour ce côté.', running: 'Recherche du ballon …',
    both: 'Les deux trouvent le ballon', onlyA: 'Seul A', onlyB: 'Seul B',
  },
} satisfies Record<Language, unknown>;

const SHARES = [0.25, 0.5, 0.75, 1];
const SECONDS = ['25', '60', '300'];
const STATES: TrackState[] = ['detected', 'interpolated', 'coasting', 'lost'];
const percent = (value: number) => `${Math.round(value * 100)} %`;

/** Ball tracking of the four-step interface. All state is shared with the old view (useBallTracking). */
export default function TrackingView(props: BallTrackingProps & { onCheck: () => void }) {
  const s = text[props.language];
  const view = useBallTracking(props);
  const { t, h, compare, preparedA, preparedB, time, duration, step } = view;
  const busy = props.busy;
  const slots: Slot[] = compare ? ['a', 'b'] : ['a'];
  const started = compare || preparedA || view.runningSlot;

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
  const pick = (slot: Slot, first: boolean) => <button data-hint={h.pickClip} type="button" className={first ? 'primary-button' : 'secondary-button'} onClick={() => void view.run(slot)} disabled={busy}>{first ? s.pick : s.other}</button>;

  return <div className="steps-scroll"><div className="steps-content tracking">
    <div className="steps-title"><div><h2>{s.title}</h2><p>{s.intro}</p></div>
      <div className="segmented" role="group">
        <button data-hint={s.oneHint} type="button" className={compare ? '' : 'active'} aria-pressed={!compare} onClick={() => view.setCompare(false)}>{s.one}</button>
        <button data-hint={s.twoHint} type="button" className={compare ? 'active' : ''} aria-pressed={compare} onClick={() => view.setCompare(true)}>{s.two}</button>
      </div></div>
    <section className="steps-panel tracking-setup">
      <div className="tracking-row">{!compare && model('a')}{section}{!compare && pick('a', !preparedA)}</div>
      <details className="steps-advanced"><summary>{s.more}</summary><div className="tracking-row">
        <label className="steps-field" data-hint={h.simulationStart}>{s.from}<input type="number" min={0} value={view.start} disabled={busy} onChange={(event) => view.setStart(event.target.value)} /></label>
        <label className="steps-field" data-hint={h.simulationEvery}>{s.every}<select value={view.every} disabled={busy} onChange={(event) => view.setEvery(Number(event.target.value))}>{[1, 2, 3, 4, 6, 12].map((n) => <option key={n} value={n}>{12 / n}</option>)}</select></label>
        <label className="steps-field" data-hint={s.bridgeHint}>{s.bridge}<input type="range" min={0} max={5} step={0.1} value={view.lookaheadSeconds} onChange={(event) => view.setLookaheadSeconds(Number(event.target.value))} /><span>{view.lookaheadSeconds.toFixed(1)} s</span></label>
      </div>{view.every >= 4 && <p>{s.sparse}</p>}</details>
    </section>
    {view.asking && <div className="steps-offer" role="group" aria-label={t.reanalyse}><span>{t.reanalyse}</span><div className="tracking-row">
      <button data-hint={h.reanalyseNo} type="button" className="plain" onClick={view.decline}>{t.reanalyseNo}</button>
      <button data-hint={h.reanalyseYes} type="button" onClick={() => void view.run('a', false, true)}>{t.reanalyseYes}</button></div></div>}
    {view.gapsSent && !busy && !props.error && props.message && <div className="steps-undo" role="status"><span>{props.message}</span><button data-hint={s.check} type="button" className="secondary-button" onClick={props.onCheck}>{s.check}</button></div>}
    {started && <div className={compare ? 'tracking-sides two' : 'tracking-sides'}>{slots.map((slot) => {
      const prepared = view.runningSlot === slot ? null : slot === 'a' ? preparedA : preparedB;
      return <div key={slot} className="tracking-side">
        {compare && <div className="tracking-row"><b className="tracking-slot">{slot.toUpperCase()}</b>{model(slot)}{pick(slot, !prepared)}
          {slot === 'b' && <button data-hint={h.sameVideo} type="button" className="secondary-button" onClick={() => void view.run('b', true)} disabled={busy || !preparedA}>{s.same}</button>}</div>}
        {prepared ? <SimulationStage prepared={prepared} index={indexAt(prepared, time)} api={props.api} slot={slot} natural /> : <div className="tracking-wait">{view.runningSlot === slot ? s.running : s.emptySide}</div>}
        {prepared && <Summary prepared={prepared} s={s} partial={t.partial} />}
      </div>;
    })}</div>}
    {view.shown.length > 0 && <div className="tracking-transport">
      <button data-hint={h.playPause} type="button" aria-label={view.isPlaying ? s.pause : s.play} onClick={() => view.setIsPlaying((value) => !value)}><svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true"><path d={view.isPlaying ? 'M3 2h4v12H3zM9 2h4v12H9z' : 'M3 1.5l11 6.5-11 6.5z'} fill="currentColor" /></svg></button>
      <input type="range" aria-label={s.position} min={0} max={Math.max(0, duration - step)} step={step} value={Math.min(time, Math.max(0, duration - step))} onChange={(event) => view.setTime(Number(event.target.value))} />
      <span>{time.toFixed(1)} / {duration.toFixed(1)} s</span>
    </div>}
    {view.difference && <dl className="tracking-difference">{([[s.both, view.difference.both], [s.onlyA, view.difference.onlyA], [s.onlyB, view.difference.onlyB]] as [string, number][]).map(([label, value]) => <div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}</dl>}
    {view.shown.length > 0 && <div className={compare ? 'tracking-sides two' : 'tracking-sides'}>{slots.map((slot) => {
      const prepared = view.runningSlot === slot ? null : slot === 'a' ? preparedA : preparedB;
      return <div key={slot} className="tracking-side">{prepared && <SceneList prepared={prepared} index={indexAt(prepared, time)} picked={view.pickedFor(slot)} busy={busy} t={t} h={h} onJump={(scene) => view.jumpTo(prepared, scene)} onToggle={(id) => view.toggleScene(slot, id)} onAdopt={(scenes) => void view.addScenes(slot, scenes)} />}</div>;
    })}</div>}
  </div></div>;
}

/** How much of the time the ball was followed: one sentence and one bar that is its own legend. */
function Summary({ prepared, s, partial }: { prepared: Prepared; s: (typeof text)[Language]; partial: string }) {
  const summary = summarize(prepared);
  const share = (state: TrackState) => summary.total ? summary.counts[state] / summary.total : 0;
  const color = (state: TrackState) => state === 'lost' ? 'var(--fill)' : stateColor[state];
  const cut = prepared.simulation.partial;
  return <section className="steps-panel tracking-summary">
    <h3>{s.tracked(percent(summary.tracked))}</h3>
    <p>{[prepared.simulation.model, prepared.simulation.video, summary.avgConfidence == null ? null : s.confidence(percent(summary.avgConfidence))].filter(Boolean).join(', ')}</p>
    <div className="tracking-bar" aria-hidden="true">{STATES.map((state) => share(state) > 0 && <i key={state} style={{ width: `${share(state) * 100}%`, background: color(state) }} />)}</div>
    <ul>{STATES.map((state) => <li key={state}><i style={{ background: color(state) }} />{s.states[state]} {percent(share(state))}</li>)}</ul>
    {cut && <p>{partial.replace('{done}', String(cut.done)).replace('{total}', String(cut.total))}</p>}
  </section>;
}
